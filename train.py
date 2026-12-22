"""Run with Python 3.12, tensorflow-cpu==2.22.1, numpy, Pillow and matplotlib."""
import os, urllib.request, zipfile, json
from pathlib import Path
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','7')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
import numpy as np
from PIL import Image
import tensorflow as tf
tf.keras.utils.set_random_seed(42)
root=Path('PennFudanPed')
if not root.exists():
    urllib.request.urlretrieve('https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip','data.zip')
    with zipfile.ZipFile('data.zip') as archive:
        archive.extractall()
names=sorted(p.stem for p in (root/'PNGImages').glob('*.png'))
assert len(set(names))==170
np.random.default_rng(42).shuffle(names)
X,Y=[],[]
for name in names:
    im=Image.open(root/'PNGImages'/(name+'.png')).convert('RGB')
    mask=Image.open(root/'PedMasks'/(name+'_mask.png'))
    assert im.size==mask.size
    X.append(np.asarray(im.resize((128,128),Image.Resampling.BILINEAR)))
    Y.append(np.asarray(mask.resize((128,128),Image.Resampling.NEAREST))>0)
X=np.asarray(X,dtype='float32')/255
Y=np.asarray(Y,dtype='float32')[...,None]
json.dump(dict(train=names[:119],validation=names[119:144],test=names[144:]),open('split.json','w'),indent=2)
from tensorflow.keras import layers, Model

def conv_block(x, filters):
    """Two 3x3 convolutions with ReLU activation."""
    x = layers.Conv2D(filters, 3, padding="same",
                      activation="relu",
                      kernel_initializer="he_normal")(x)
    x = layers.Conv2D(filters, 3, padding="same",
                      activation="relu",
                      kernel_initializer="he_normal")(x)
    return x

def build_unet(input_shape=(128, 128, 3)):
    inputs = layers.Input(shape=input_shape)

    # Encoder: feature extraction and downsampling
    c1 = conv_block(inputs, 32)
    p1 = layers.MaxPooling2D(pool_size=(2, 2))(c1)

    c2 = conv_block(p1, 64)
    p2 = layers.MaxPooling2D(pool_size=(2, 2))(c2)

    c3 = conv_block(p2, 128)
    p3 = layers.MaxPooling2D(pool_size=(2, 2))(c3)

    c4 = conv_block(p3, 256)
    p4 = layers.MaxPooling2D(pool_size=(2, 2))(c4)

    # Bottleneck
    b = conv_block(p4, 512)

    # Decoder: upsample and fuse encoder features
    u4 = layers.Conv2DTranspose(256, 2, strides=2,
                               padding="same")(b)
    u4 = layers.Concatenate()([u4, c4])
    d4 = conv_block(u4, 256)

    u3 = layers.Conv2DTranspose(128, 2, strides=2,
                               padding="same")(d4)
    u3 = layers.Concatenate()([u3, c3])
    d3 = conv_block(u3, 128)

    u2 = layers.Conv2DTranspose(64, 2, strides=2,
                               padding="same")(d3)
    u2 = layers.Concatenate()([u2, c2])
    d2 = conv_block(u2, 64)

    u1 = layers.Conv2DTranspose(32, 2, strides=2,
                               padding="same")(d2)
    u1 = layers.Concatenate()([u1, c1])
    d1 = conv_block(u1, 32)

    # One sigmoid probability per pixel (binary segmentation)
    outputs = layers.Conv2D(1, 1, activation="sigmoid")(d1)

    return Model(inputs=inputs, outputs=outputs, name="U-Net")

model = build_unet(input_shape=(128, 128, 3))

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

log=tf.keras.callbacks.CSVLogger('history.csv')
best=tf.keras.callbacks.ModelCheckpoint('best.weights.h5',monitor='val_loss',save_best_only=True,save_weights_only=True)
model.fit(X[:119],Y[:119],validation_data=(X[119:144],Y[119:144]),epochs=20,batch_size=8,verbose=2,callbacks=[log,best])
model.load_weights('best.weights.h5')
prob=model.predict(X[144:],verbose=0)
np.savez('test.npz',x=X[144:],y=Y[144:],p=prob)
def metrics(y,p):
    a,b=y>0,p>=0.5
    tp=int((a&b).sum())
    return dict(dice=2*tp/int(a.sum()+b.sum()),iou=tp/int((a|b).sum()),accuracy=float((a==b).mean()))
print(metrics(Y[144:],prob))
