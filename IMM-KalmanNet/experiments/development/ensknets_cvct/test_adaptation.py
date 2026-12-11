import torch,numpy as np
from common import reference
from model import CVCTFusion,expert_rollout,objective


def test_initial_fusion_is_uniform_uncorrected_experts():
 torch.set_num_threads(1);torch.manual_seed(17);net=CVCTFusion().eval();x=torch.randn(3,30,2,4);y=torch.randn(3,30,2)
 out,logits=net(x,y);torch.testing.assert_close(out,x.mean(2));torch.testing.assert_close(logits,torch.zeros_like(logits))
 loss=objective(out,torch.randn_like(out),logits,torch.randint(2,(3,30)),torch.tensor(2.));loss.backward()
 for head in [net.corrector.output,net.classifier.output]:assert head.weight.grad is not None and head.weight.grad.abs().sum()>0


def test_same_two_frame_initialization_and_raw_identity_covariance():
 A=np.array([[1,1,0,0],[0,1,0,0],[0,0,1,1],[0,0,0,1.]])
 H=np.array([[1,0,0,0],[0,0,1,0.]])
 net=reference.GainExpert(A,H,np.eye(4)/150,np.eye(2));y=torch.randn(2,25,2)
 x,_,ss=expert_rollout(net,y,np.sqrt(150))
 torch.testing.assert_close(x[:,:2,:][:,:,[0,2]],y[:,:2]);torch.testing.assert_close(x[:,:2,:][:,:,[1,3]],torch.zeros(2,2,2))
 torch.testing.assert_close(ss[:,0],torch.eye(2).expand(2,-1,-1)*(1+1/150))
 assert torch.isfinite(x).all()
