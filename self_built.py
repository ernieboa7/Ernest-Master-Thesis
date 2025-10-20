# Create a convolutional block and dense model

def con_block(filters):
    blk_c = tf.keras.Sequential([
        tf.keras.layers.SeparableConv2D(filters, 3, activation='relu', padding='same'),
        tf.keras.layers.SeparableConv2D(filters, 3, activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPool2D()
    ]
    )
    
    return blk_c


def den_block(units, dropout_rate):
    blk_d = tf.keras.Sequential([
        tf.keras.layers.Dense(units, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(dropout_rate)
    ])
    
    return blk_d


def build_model():
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(image_size[0], image_size[1], 3)),
        
        tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same'),
        tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same'),
        tf.keras.layers.MaxPool2D(),
        
        con_block(32),
        con_block(64),
        
        con_block(128),
        tf.keras.layers.Dropout(0.2),
        
        con_block(256),
        tf.keras.layers.Dropout(0.2),
        
        tf.keras.layers.Flatten(),
        den_block(512, 0.7),
        den_block(128, 0.5),
        den_block(64, 0.3),
        
        tf.keras.layers.Dense(1, activation='softmax')
    ])
    
    return model
        
        
'''CORRECTING DATA INBALANCE IN THE DATASET'''
init_bias = np.log([count_pneumonia/count_normal])
print(init_bias)


wgt_for_0 = (1 / count_normal)*(count_train)/2.0 
wgt_for_1 = (1 / count_pneumonia)*(count_train)/2.0

class_wgt = {0: wgt_for_0, 1: wgt_for_1}

print('Weight for class 0: ', wgt_for_0)
print('Weight for class 1: ', wgt_for_1) 


optimizer = Adam(learning_rate=0.01)
loss = CategoricalCrossentropy()
#loss = CategoricalCrossentropy()
metrics = [Accuracy()]

''' TRAINING THE CNN MODEL '''  

with strategy.scope():
    model = build_model()

    METRICS = [
        'accuracy',
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall')        
    ]
    
    model.compile(
        optimizer= optimizer,
        loss='categorical_crossentropy',
        metrics=METRICS
        )
    

history = model.fit(
    train_data,  
    train_labels,
    batch_size,
    epochs,
    validation_data=(val_data, val_labels) # Numerical data for validation
)



''' FINE TUNING THE MODEL'''
checkpoint_cb = tf.keras.callbacks.ModelCheckpoint("xray_model.h5", save_best_only=True)
                                                    
early_stopping_cb = tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)

def expo_decay(lr, sc):
    def expo_decay_fn(epoch):
        return lr * 0.1 **(epoch / sc)
    return expo_decay_fn

expo_decay_fn = expo_decay(0.01, 20)

lr_scheduler = tf.keras.callbacks.LearningRateScheduler(expo_decay_fn)
  
  
history = model.fit(
    train_data,  # Numerical data for training
    train_labels,
    batch_size,
    epochs,
    validation_data= (val_data, val_labels), # Numerical data for validation
    callbacks=[checkpoint_cb, early_stopping_cb, lr_scheduler]
)

loss, acc, prec, rec = model.evaluate(test_ds)