import torch
print('PyTorch:',torch.__version__)
print('Runtime CUDA:',torch.version.cuda)
print('CUDA available:',torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:',torch.cuda.get_device_name(0))
    print('VRAM GiB:',round(torch.cuda.get_device_properties(0).total_memory/2**30,2))
    x=torch.ones((128,128),device='cuda')
    print('GPU matmul:',(x@x)[0,0].item())
