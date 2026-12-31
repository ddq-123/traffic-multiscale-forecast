"""跨尺度模型训练引擎：三路输入的前向/反向、指标计算与推理。"""
import torch
import torch.nn as nn
import torch.optim as optim

import util
from model_multiscale import CrossScaleModel


class MSTrainer:
    def __init__(self, scaler, in_dim, seq_len, num_nodes, nhid, dropout, lrate, wdecay, device,
                 supports, use_day=True, use_week=True, use_cross=True, fusion='progressive',
                 amp=False):
        self.model = CrossScaleModel(
            device, num_nodes, in_dim=in_dim, seq_len=seq_len, out_dim=seq_len,
            channels=nhid, dropout=dropout, supports=supports,
            use_day=use_day, use_week=use_week, use_cross=use_cross, fusion=fusion,
        )
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.loss = util.masked_mae
        self.scaler = scaler
        self.clip = 5
        self.device = device
        self.amp = amp and device.type == 'cuda'
        self.amp_scaler = torch.amp.GradScaler('cuda', enabled=self.amp)

    @staticmethod
    def _to_device(x, device):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    def _run(self, x_h, x_d, x_w, y):
        """统一前向：返回 (predict, real)，形状均为 (B, 1, N, H)。"""
        x_h = self._to_device(x_h, self.device)
        x_d = self._to_device(x_d, self.device)
        x_w = self._to_device(x_w, self.device)
        y = self._to_device(y, self.device)
        output = self.model(x_h, x_d, x_w)              # (B, H, N, 1)
        output = output.transpose(1, 3)                 # (B, 1, N, H)
        real = y[:, 0, :, :].unsqueeze(1)               # 只取流量通道作标签
        predict = self.scaler.inverse_transform(output)
        return predict, real

    def train(self, x_h, x_d, x_w, y):
        self.model.train()
        self.optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=self.amp):
            predict, real = self._run(x_h, x_d, x_w, y)
            loss = self.loss(predict, real, 0.0)
        if self.amp:
            self.amp_scaler.scale(loss).backward()
            self.amp_scaler.unscale_(self.optimizer)
            if self.clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
            self.amp_scaler.step(self.optimizer)
            self.amp_scaler.update()
        else:
            loss.backward()
            if self.clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
            self.optimizer.step()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mape, rmse

    def eval(self, x_h, x_d, x_w, y):
        self.model.eval()
        with torch.no_grad():
            predict, real = self._run(x_h, x_d, x_w, y)
            loss = self.loss(predict, real, 0.0)
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mape, rmse

    def predict(self, x_h, x_d, x_w):
        """推理：返回 (B, H, N) 的真实量纲预测。"""
        self.model.eval()
        with torch.no_grad():
            x_h = self._to_device(x_h, self.device)
            x_d = self._to_device(x_d, self.device)
            x_w = self._to_device(x_w, self.device)
            output = self.model(x_h, x_d, x_w).transpose(1, 3)   # (B, 1, N, H)
            output = self.scaler.inverse_transform(output)
        return output.squeeze(1)                                 # (B, N, H)
