import util
import argparse
from model import *
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--device',type=str,default='cuda:0',help='')
parser.add_argument('--data',type=str,default='data/PEMS04',help='data path')
parser.add_argument('--adjdata',type=str,default='data/adj_mx_pems04.pkl',help='adj data path')
parser.add_argument('--adjtype',type=str,default='doubletransition',help='adj type')
parser.add_argument('--gcn_bool',action='store_true',help='whether to add graph convolution layer')
parser.add_argument('--aptonly',action='store_true',help='whether only adaptive adj')
parser.add_argument('--addaptadj',action='store_true',help='whether add adaptive adj')
parser.add_argument('--randomadj',action='store_true',help='whether random initialize adaptive adj')
parser.add_argument('--seq_length',type=int,default=12,help='')
parser.add_argument('--nhid',type=int,default=32,help='')
parser.add_argument('--in_dim',type=int,default=2,help='inputs dimension')
parser.add_argument('--num_nodes',type=int,default=307,help='number of nodes')
parser.add_argument('--batch_size',type=int,default=64,help='batch size')
parser.add_argument('--dropout',type=float,default=0.3,help='dropout rate')
parser.add_argument('--checkpoint',type=str,required=True,help='checkpoint path')
parser.add_argument('--use_dynamic_adj',action='store_true',help='use dynamic adjacency')
parser.add_argument('--use_bilstm',action='store_true',help='use Bi-LSTM branch')
parser.add_argument('--alpha',type=float,default=None,help='fixed alpha')

args = parser.parse_args()

def main():
    device = torch.device(args.device)

    _, _, adj_mx = util.load_adj(args.adjdata, args.adjtype)
    _, _, raw_adj_mx = util.load_pickle(args.adjdata)
    supports = [torch.tensor(i).to(device) for i in adj_mx]
    
    if args.randomadj:
        adjinit = None
    else:
        adjinit = supports[0]

    if args.aptonly:
        supports = None

    model = gwnet(device, args.num_nodes, args.dropout, supports=supports, 
                  gcn_bool=args.gcn_bool, addaptadj=args.addaptadj, aptinit=adjinit,
                  adj_mx=raw_adj_mx, use_dynamic_adj=args.use_dynamic_adj, 
                  use_bilstm=args.use_bilstm, alpha=args.alpha,
                  in_dim=args.in_dim, out_dim=args.seq_length, 
                  residual_channels=args.nhid, dilation_channels=args.nhid,
                  skip_channels=args.nhid * 8, end_channels=args.nhid * 16)
    model.to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    print('model loaded successfully')

    dataloader = util.load_dataset(args.data, args.batch_size, args.batch_size, args.batch_size)
    scaler = dataloader['scaler']
    outputs = []
    realy = torch.Tensor(dataloader['y_test']).to(device)
    realy = realy.transpose(1,3)[:,0,:,:]

    for iter, (x, y) in enumerate(dataloader['test_loader'].get_iterator()):
        testx = torch.Tensor(x).to(device)
        testx = testx.transpose(1,3)
        with torch.no_grad():
            preds = model(testx).transpose(1,3)
        outputs.append(preds.squeeze())

    yhat = torch.cat(outputs, dim=0)
    yhat = yhat[:realy.size(0),...]

    amae = []
    amape = []
    armse = []
    print("\n--- Test Results ---")
    for i in range(12):
        pred = scaler.inverse_transform(yhat[:,:,i])
        real = realy[:,:,i]
        metrics = util.metric(pred, real)
        log = 'Horizon {:d}: Test MAE={:.4f}, Test MAPE={:.4f}%, Test RMSE={:.4f}'
        print(log.format(i+1, metrics[0], metrics[1], metrics[2]))
        amae.append(metrics[0])
        amape.append(metrics[1])
        armse.append(metrics[2])

    avg_mae = np.mean(amae)
    avg_mape = np.mean(amape)
    avg_rmse = np.mean(armse)
    log = '\nAverage over 12 horizons: Test MAE={:.4f}, Test MAPE={:.4f}%, Test RMSE={:.4f}'
    print(log.format(avg_mae, avg_mape, avg_rmse))
    print(f"alpha={args.alpha}, MAE={avg_mae:.4f}, MAPE={avg_mape:.4f}%, RMSE={avg_rmse:.4f}")

if __name__ == "__main__":
    main()