"""Run after train.py to build the files used by the interactive report."""
from pathlib import Path
import h5py,json,csv
import numpy as np
from PIL import Image
out=Path('.')
f=h5py.File('best.weights.h5','r')
params=[]
for prefix,count in [('conv2d',19),('conv2d_transpose',4)]:
    for i in range(count):
        group=f['layers'][prefix+('_'+str(i) if i else '')]['vars']
        params.extend([group[str(j)][:] for j in range(2)])
json.dump([a.shape for a in params],open('shapes.json','w'))
blob=b''.join(a.astype('<f4').tobytes() for a in params)
for i in range(4):
    Path(f'weights{i}.bin').write_bytes(blob[i*8000000:(i+1)*8000000])
d=np.load('test.npz')
names=json.load(open('split.json'))['test']
rows=[]
def scores(y,p):
    a,b=y>0,p>=.5
    tp=int((a&b).sum())
    fp=int((~a&b).sum())
    fn=int((a&~b).sum())
    return dict(dice=2*tp/(2*tp+fp+fn),iou=tp/(tp+fp+fn),acc=float((a==b).mean()),fp=fp,fn=fn,tp=tp)
for name,x,y,p in zip(names,d['x'],d['y'],d['p']):
    Image.open('PennFudanPed/PNGImages/'+name+'.png').convert('RGB').save(name+'.jpg',quality=95)
    Image.fromarray((x*255).round().astype('uint8')).save(name+'-input.png')
    Image.fromarray((y.squeeze()*255).astype('uint8')).save(name+'-truth.png')
    Image.fromarray((p.squeeze()>=.5).astype('uint8')*255).save(name+'-pred.png')
    rows.append(dict(name=name,**scores(y,p)))
log=list(csv.DictReader(open('history.csv')))
assert len(log)==20
result=dict(rows=rows,overall=scores(d['y'],d['p']),loss=[float(r['loss']) for r in log],val=[float(r['val_loss']) for r in log])
json.dump(result,open('results.json','w'))
print(result['overall'])
