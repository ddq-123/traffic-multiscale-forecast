import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import sys


class nconv(nn.Module):
    def __init__(self):
        super(nconv,self).__init__()

    def forward(self,x, A):
        x = torch.einsum('ncvl,vw->ncwl',(x,A))
        return x.contiguous()

class linear(nn.Module):
    def __init__(self,c_in,c_out):
        super(linear,self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0,0), stride=(1,1), bias=True)

    def forward(self,x):
        return self.mlp(x)

class gcn(nn.Module):
    def __init__(self,c_in,c_out,dropout,support_len=3,order=2):
        super(gcn,self).__init__()
        self.nconv = nconv()
        c_in = (order*support_len+1)*c_in
        self.mlp = linear(c_in,c_out)
        self.dropout = dropout
        self.order = order

    def forward(self,x,support):
        out = [x]
        for a in support:
            x1 = self.nconv(x,a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1,a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out,dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


class gwnet(nn.Module):
    def __init__(self, device, num_nodes, dropout=0.3, supports=None, gcn_bool=True, addaptadj=True, aptinit=None, adj_mx=None, use_dynamic_adj=False, use_bilstm=False, alpha=None, in_dim=2,out_dim=12,residual_channels=32,dilation_channels=32,skip_channels=256,end_channels=512,kernel_size=2,blocks=4,layers=2):
        super(gwnet, self).__init__()
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers
        self.gcn_bool = gcn_bool
        self.addaptadj = addaptadj
        self.use_dynamic_adj = use_dynamic_adj
        self.use_bilstm = use_bilstm

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()

        self.start_conv = nn.Conv2d(in_channels=in_dim,
                                    out_channels=residual_channels,
                                    kernel_size=(1,1))
        self.supports = supports

        receptive_field = 1

        self.supports_len = 0
        if supports is not None:
            self.supports_len += len(supports)

        if gcn_bool and addaptadj:
            if supports is None:
                self.supports = []

            # ---- 可学习静态邻接矩阵（nodevec，旧版 + 新版共用） ----
            if aptinit is None:
                self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10).to(device), requires_grad=True)
                self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes).to(device), requires_grad=True)
            else:
                m, p, n = torch.svd(aptinit)
                initemb1 = torch.mm(m[:, :10], torch.diag(p[:10] ** 0.5))
                initemb2 = torch.mm(torch.diag(p[:10] ** 0.5), n[:, :10].t())
                self.nodevec1 = nn.Parameter(initemb1, requires_grad=True).to(device)
                self.nodevec2 = nn.Parameter(initemb2, requires_grad=True).to(device)

            if use_dynamic_adj:
                # ---- 预定义距离矩阵（从原始距离数据加载，不可训练） ----
                if adj_mx is not None:
                    adj_mx_tensor = torch.FloatTensor(adj_mx).to(device)
                    adj_mx_norm = adj_mx_tensor / (adj_mx_tensor.sum(dim=1, keepdim=True) + 1e-8)
                    self.register_buffer('predefined_adj', adj_mx_norm)
                else:
                    self.register_buffer('predefined_adj', torch.eye(num_nodes).to(device))

                # ---- 输入依赖动态修正：用输入特征计算空间注意力残差 ----
                self.dyn_embed_dim = 10
                self.dyn_embed = nn.Conv2d(in_dim, self.dyn_embed_dim, kernel_size=(1, 1))
                self.dyn_Q = nn.Conv2d(self.dyn_embed_dim, self.dyn_embed_dim, kernel_size=(1, 1))
                self.dyn_K = nn.Conv2d(self.dyn_embed_dim, self.dyn_embed_dim, kernel_size=(1, 1))

                # ---- 融合权重（静态 vs 动态 + 距离先验） ----
                if alpha is not None:
                    # 固定 alpha 模式（调参用），不可训练
                    self.register_buffer('adj_alpha', torch.tensor(float(alpha)).to(device))
                else:
                    # 可学习 alpha 模式（默认）
                    self.adj_alpha = nn.Parameter(torch.tensor(0.7).to(device))

            self.supports_len += 1


        # ---- Bi-LSTM 分支：捕获长期时间依赖 ----
        if use_bilstm:
            self.bilstm = nn.LSTM(
                input_size=residual_channels,
                hidden_size=residual_channels,
                num_layers=2,
                bidirectional=True,
                batch_first=True,
                dropout=dropout
            )
            # Bi-LSTM 输出是 2 * residual_channels（双向），投影到 skip_channels
            self.bilstm_skip_proj = nn.Conv2d(2 * residual_channels, skip_channels, kernel_size=(1, 1))


        for b in range(blocks):
            additional_scope = kernel_size - 1
            new_dilation = 1
            for i in range(layers):
                # dilated convolutions
                self.filter_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                   out_channels=dilation_channels,
                                                   kernel_size=(1,kernel_size),dilation=new_dilation))

                self.gate_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                 out_channels=dilation_channels,
                                                 kernel_size=(1, kernel_size), dilation=new_dilation))

                # 1x1 convolution for residual connection
                self.residual_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                     out_channels=residual_channels,
                                                     kernel_size=(1, 1)))

                # 1x1 convolution for skip connection
                self.skip_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                 out_channels=skip_channels,
                                                 kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(residual_channels))
                new_dilation *=2
                receptive_field += additional_scope
                additional_scope *= 2
                if self.gcn_bool:
                    self.gconv.append(gcn(dilation_channels,residual_channels,dropout,support_len=self.supports_len))



        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels,
                                  out_channels=end_channels,
                                  kernel_size=(1,1),
                                  bias=True)

        self.end_conv_2 = nn.Conv2d(in_channels=end_channels,
                                    out_channels=out_dim,
                                    kernel_size=(1,1),
                                    bias=True)

        self.receptive_field = receptive_field



    def forward(self, input):
        in_len = input.size(3)
        if in_len<self.receptive_field:
            x = nn.functional.pad(input,(self.receptive_field-in_len,0,0,0))
        else:
            x = input
        x = self.start_conv(x)
        skip = 0

        # 保存 Bi-LSTM 输入（start_conv 后的特征）
        x_bilstm_input = x if self.use_bilstm else None

        # ---- 动态邻接矩阵 ----
        new_supports = None
        if self.gcn_bool and self.addaptadj and self.supports is not None:
            if self.use_dynamic_adj:
                # 改进版：静态基座 + 距离先验 + 输入依赖动态修正
                adp_static = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)

                input_pooled = input.mean(dim=-1, keepdim=True)
                embed = F.relu(self.dyn_embed(input_pooled))
                Q = self.dyn_Q(embed).squeeze(-1).mean(dim=0)
                K = self.dyn_K(embed).squeeze(-1).mean(dim=0)
                adp_dynamic = F.softmax(F.relu(torch.mm(Q.T, K)), dim=1)

                adp_fused = (self.adj_alpha * adp_static
                             + 0.1 * self.predefined_adj
                             + (0.9 - self.adj_alpha) * adp_dynamic)
                adp_fused = F.softmax(F.relu(adp_fused), dim=1)
            else:
                # 原版：纯可学习静态邻接矩阵
                adp_fused = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)

            new_supports = self.supports + [adp_fused]

        # WaveNet layers
        for i in range(self.blocks * self.layers):

            #            |----------------------------------------|     *residual*
            #            |                                        |
            #            |    |-- conv -- tanh --|                |
            # -> dilate -|----|                  * ----|-- 1x1 -- + -->	*input*
            #                 |-- conv -- sigm --|     |
            #                                         1x1
            #                                          |
            # ---------------------------------------> + ------------->	*skip*

            #(dilation, init_dilation) = self.dilations[i]

            #residual = dilation_func(x, dilation, init_dilation, i)
            residual = x
            # dilated convolution
            filter = self.filter_convs[i](residual)
            filter = torch.tanh(filter)
            gate = self.gate_convs[i](residual)
            gate = torch.sigmoid(gate)
            x = filter * gate

            # parametrized skip connection

            s = x
            s = self.skip_convs[i](s)
            try:
                skip = skip[:, :, :,  -s.size(3):]
            except:
                skip = 0
            skip = s + skip


            if self.gcn_bool and self.supports is not None:
                if self.addaptadj:
                    x = self.gconv[i](x, new_supports)
                else:
                    x = self.gconv[i](x,self.supports)
            else:
                x = self.residual_convs[i](x)

            x = x + residual[:, :, :, -x.size(3):]


            x = self.bn[i](x)

        # ---- Bi-LSTM 分支融合：长期时间依赖 + 短期扩张卷积 ----
        if self.use_bilstm and x_bilstm_input is not None:
            B, C, N, T = x_bilstm_input.shape
            # (B, C, N, T) → (B*N, T, C) for LSTM
            x_bilstm = x_bilstm_input.permute(0, 2, 3, 1).reshape(B * N, T, C)
            bilstm_out, _ = self.bilstm(x_bilstm)  # (B*N, T, 2*C)
            bilstm_out = bilstm_out.reshape(B, N, T, -1).permute(0, 3, 1, 2)  # (B, 2*C, N, T)
            bilstm_skip = self.bilstm_skip_proj(bilstm_out)  # (B, skip_channels, N, T)
            # 对齐时间维度
            bilstm_skip = bilstm_skip[:, :, :, -skip.size(3):]
            skip = skip + bilstm_skip

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)
        return x





