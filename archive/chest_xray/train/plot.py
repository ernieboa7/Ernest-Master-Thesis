import matplotlib.pyplot as plt
from train_cnn import image_batch, label_batch



def show_batch(image_batch, label_batch):
    batch_size = len(image_batch)
    plt.figure(figsize=(12,10))
    for n in range(batch_size):
        ax = plt.subplot(5,5,n+1)
        plt.imshow(image_batch[n])
        if label_batch[n]:
            plt.title("PNEUMONIA")
        else:
            plt.title("NORMAL")
        plt.axis("off")
    plt.show()
        
'''def show_batch(image_batch, label_batch):
    batch_size = len(image_batch)  # Get the size of the batch
    for n in range(batch_size):
        if n < batch_size:
            plt.imshow(image_batch[n])
            plt.title(label_batch[n])
            plt.show()
            
'''
        
        
show_batch(image_batch.numpy(), label_batch.numpy())        