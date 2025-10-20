# SETTING UP AND LOADING OF PACKAGES

import re
import os
import numpy as np
import pandas as pd
import tensorflow as tsf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import seaborn as sns
from tensorflow.keras.metrics import Accuracy
import math 
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy, BinaryCrossentropy








strategy = tsf.distribute.MirroredStrategy()
autotune = tsf.data.experimental.AUTOTUNE
bat_size = 172
pix_size = [150, 150]
epo = 10


# LOADING DATASET, TESTING, EVALUATION OF PERFORMANCE AND HYPERPARAMETER TUNING.


file_x = tsf.io.gfile.glob(str('archive/chest_xray/train/*/*'))
file_y = tsf.io.gfile.glob(str('archive/chest_xray/val/*/*'))
#file1= tf.io.gfile.glob(str('pneumonia_folder1/*'))
mainfile =np.concatenate([file_x, file_y])
print('traindata_count', len(mainfile))



# Spliting the merge dataset into traing and validation dataset
train_dir, val_dir = train_test_split(mainfile, test_size=0.2)


count_norm = len([dir for dir in train_dir if "NORMAL" in dir])
print("Normal images count in training set: " + str(count_norm))

count_pneu = len([dir for dir in train_dir if "PNEUMONIA" in dir])
print("Pneumonia images count in training set: " + str(count_pneu))


# The above codes shows that we have a imbalance in our data. 
# This will be corrected later on.



train_list = tsf.data.Dataset.from_tensor_slices(train_dir)
val_list = tsf.data.Dataset.from_tensor_slices(val_dir)


    
        
'''To check if our data is properly splitted into 0.8 training data 
and 0.2 validating data'''    
count_traindata = tsf.data.experimental.cardinality(train_list).numpy()
print("Training data count: " + str(count_traindata))

count_valdata = tsf.data.experimental.cardinality(val_list).numpy()
print("Validating images count: " + str(count_valdata))



# To determine the number of classes we have in the train data.
classes = np.array([str(tsf.strings.split(a, os.path.sep)[-1].numpy())[2:-1]
                        for a in mainfile]) 
print('class_name:', classes)   

'''
Top map each filename to the corresponding (image, label) pair. 
The following methods will help us do that.

There are two labels, rewrite the label so that 1 or True indicates pneumonia and 0 or False indicates normal.''' 


def get_labels(dir_path):
    # convert the path to a list of path components
    pat = tsf.strings.split(dir_path, os.path.sep)
    return pat[-2] == "PNEUMONIA"


'''CNNs works works better with smaller data therefore reduction is essential'''

def decode_pix(pix):
  # convert the compressed string to a 3D uint8 tensor
  pix = tsf.image.decode_jpeg(pix, channels=3)
  # Use `convert_image_dtype` to convert to floats in the [0,1] range.
  pix = tsf.image.convert_image_dtype(pix, tsf.float32)
  # resize the image to the desired size.
  return tsf.image.resize(pix, pix_size)


def process_path(dir_pat):
    labels = get_labels(dir_pat)
    # load the raw data from the file as a string
    pix = tsf.io.read_file(dir_pat)
    pix = decode_pix(pix)
    return pix, labels

train_dats = train_list.map(process_path, num_parallel_calls=autotune)

val_dats = val_list.map(process_path, num_parallel_calls=autotune)


for pix, labels in train_dats.take(3):
    print("Image_shape: ", pix.numpy().shape)
    print("Labels: ", labels.numpy())
    
    
    
    
    
# LOADING AND FORMATTING THE TEST DATA.  
test_list_ds = tsf.data.Dataset.list_files(str('archive/chest_xray/test/*/*'))
test_image_count = tsf.data.experimental.cardinality(test_list_ds).numpy()
test_dats = test_list_ds.map(process_path, num_parallel_calls=autotune)
test_dats = test_dats.batch(bat_size)

print(test_image_count)  


# VISUALIZING THE DATA

'''Buffered could be used for prefetching so we can yield data from disk without 
having I/O become blocking.'''  

def prep_to_train(data, cache=True, shuffle_buffer_size=1000):
    
    if cache:
        if isinstance(cache, str):
            data = data.cache(cache)
        else:
            data = data.cache()

    data = data.shuffle(buffer_size=shuffle_buffer_size)
    # Repeat forever
    data = data.repeat()
    data = data.batch(bat_size)

    '''prefetch: lets the dataset fetch batches in the background while the model
    is training.'''
    data = data.prefetch(buffer_size=autotune)

    return data

'''Call the batch iteration of the training data'''
train_dats = prep_to_train(train_dats)
val_dats = prep_to_train(val_dats)

train_element_specs = train_dats.element_spec
val_element_specs = val_dats.element_spec

if train_element_specs != val_element_specs:
    raise ValueError("Element not match.")

concat_dats = train_dats.concatenate(val_dats)


train_dat, train_lab = next(iter(train_dats))
val_dat, val_lab = next(iter(val_dats))
pix_bat, lab_bat = next(iter(concat_dats))


# Visualize data

def show_images(pix_bat, lab_bat):
    bat_size = len(pix_bat)
    plt.figure(figsize=(12,10))
    for a in range(20):
        ax = plt.subplot(4,5,a+1)
        plt.imshow(pix_bat[a])
        if lab_bat[a]:
            plt.title("PNEUMONIA")
        else:
            plt.title("NORMAL")
        plt.axis("off")
    plt.show()
    
    
show_images(pix_bat.numpy(), lab_bat.numpy())    






# Create a convolutional block and dense model

def con_block(filters):
    blk_c = tsf.keras.Sequential([
        tsf.keras.layers.SeparableConv2D(filters, 3, activation='relu', padding='same'),
        tsf.keras.layers.SeparableConv2D(filters, 3, activation='relu', padding='same'),
        tsf.keras.layers.BatchNormalization(),
        tsf.keras.layers.MaxPool2D()
    ]
    )
    
    return blk_c


def den_block(dimen, dropout_rates):
    blk_d = tsf.keras.Sequential([
        tsf.keras.layers.Dense(dimen, activation='relu'),
        tsf.keras.layers.BatchNormalization(),
        tsf.keras.layers.Dropout(dropout_rates)
    ])
    
    return blk_d



def build_cus_model():
    model = tsf.keras.Sequential([
        tsf.keras.Input(shape=(pix_size[0], pix_size[1], 3)),
        
        tsf.keras.layers.Conv2D(16, 3, activation='relu', padding='same'),
        tsf.keras.layers.Conv2D(16, 3, activation='relu', padding='same'),
        tsf.keras.layers.MaxPool2D(),
        
        con_block(32),
        con_block(64),
        
        con_block(128),
        tsf.keras.layers.Dropout(0.2),
        
        con_block(256),
        tsf.keras.layers.Dropout(0.2),
        
        tsf.keras.layers.Flatten(),
        den_block(512, 0.7),
        den_block(128, 0.5),
        den_block(64, 0.3),
        
        tsf.keras.layers.Dense(1, activation='softmax')
    ])
    
    return model
        
        
'''CORRECTING DATA INBALANCE IN THE DATASET'''
init_bias = np.log([count_pneu/count_norm])
print(init_bias)



wt_for_0 = (1 / count_norm)*(count_traindata)/2.0 
wt_for_1 = (1 / count_pneu)*(count_traindata)/2.0

class_wt = {0: wt_for_0, 1: wt_for_1}

print('Weight for class 0: ', wt_for_0)
print('Weight for class 1: ', wt_for_1) 




optimizer = Adam(learning_rate=0.01)
loss = CategoricalCrossentropy()
#loss = CategoricalCrossentropy()
metrics = [Accuracy()]

''' TRAINING THE CNN MODEL '''  

with strategy.scope():
    cus_model = build_cus_model()

    METRICS = [
        'accuracy',
        tsf.keras.metrics.Precision(name='precision'),
        tsf.keras.metrics.Recall(name='recall')        
    ]
    
    cus_model.compile(
        optimizer= optimizer,
        loss='categorical_crossentropy',
        metrics=METRICS
        )
    

history = cus_model.fit(
    train_dat,  
    train_lab,
    bat_size,
    epo,
    validation_data=(val_dat, val_lab) # Numerical data for validation
)



''' FINE TUNING THE MODEL'''
checkpoint_cb = tsf.keras.callbacks.ModelCheckpoint("xray_model.h5", save_best_only=True)
                                                    
early_stopping_cb = tsf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)

def exp_decay(lr, sc):
    def exp_decay_fn(epo):
        return lr * 0.1 **(epo / sc)
    return exp_decay_fn

exp_decay_fn = exp_decay(0.01, 20)

lr_scheduler = tsf.keras.callbacks.LearningRateScheduler(exp_decay_fn)
  
  
history = cus_model.fit(
    train_dat,  # Numerical data for training
    train_lab,
    bat_size,
    epo,
    validation_data= (val_dat, val_lab), # Numerical data for validation
    callbacks=[checkpoint_cb, early_stopping_cb, lr_scheduler]
)



loss, acc, prec, rec = cus_model.evaluate(test_dats)




    
test_dat, true_lab = next(iter(test_dats))
predictions = cus_model.predict(test_dat)

print(true_lab)

print(predictions)

# Assuming test_data contains true labels and predictions contains predicted labels

assigned_labels = (predictions > 0.5).astype(int)
#assigned_labels = np.argmax(predictions, axis=1)


con_matx = confusion_matrix(true_lab, assigned_labels)
tp = con_matx[1, 1]
tn = con_matx[0, 0]
fp = con_matx[0, 1]
fn = con_matx[1, 0]


print("True Positives:", tp)
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)


accuracy = accuracy_score(true_lab, assigned_labels)
precision = precision_score(true_lab, assigned_labels)
recall = recall_score(true_lab, assigned_labels)
f1 = f1_score(true_lab, assigned_labels)


print("Confusion Matrix:")
print(con_matx)


print("Precision:", precision)
print("Recall:", recall)
print("Accuracy:", accuracy)
print("F1 Score:", f1)



print(classification_report(true_lab, assigned_labels))

# Confusion matrix visualization 

plt.figure(figsize=(8, 6))
sns.heatmap(con_matx, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()

# Create a bar chart to visualize the metrics.
metrics = ['Accuracy', 'Precision', 'Recall', 'F1_Score']
values = [accuracy, precision, recall, f1]

plt.bar(metrics, values, color=['blue', 'green', 'orange', 'red'])
plt.title('Model Evaluation Metrics')
plt.ylim(0, 1)  
plt.show()
