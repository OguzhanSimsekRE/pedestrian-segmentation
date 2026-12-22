const $=id=>document.getElementById(id),pct=x=>(100*x).toFixed(2)+'%'
let rows=[],idx=0,over=false,custom=null,worker,rev=0
function scores(r){
 return [['Dice',r.dice],['IoU',r.iou],['Pixel accuracy',r.acc]].map(([k,v])=>'<div>'+k+'<b>'+pct(v)+'</b></div>').join('')
}
function canvas(){
 const c=document.createElement('canvas');c.width=c.height=128;return c
}
async function render(){
 const version=++rev,r=custom||rows[idx]
 if(!r)return
 $('counter').textContent=custom?'Custom':(idx+1)+' / 26'
 $('name').textContent=r.name
 $('mask').setAttribute('aria-pressed',!over)
 $('overlay').setAttribute('aria-pressed',over)
 $('gt').hidden=!!custom
 $('gt').parentElement.style.gridTemplateColumns=custom?'1fr 1fr':''
 $('original').src=custom?r.src:r.name+'.jpg'
 $('scores').hidden=!!custom
 $('caption').textContent=custom?'No reference mask is available for this upload. The prediction uses a probability threshold of 0.5.':
 'White pixels mark pedestrians. The model missed '+r.fn.toLocaleString()+' foreground pixels and labeled '+r.fp.toLocaleString()+' background pixels as pedestrians.'
 if(!custom){$("scores").innerHTML=scores(r); const link=document.createElement("a");link.href=r.name+"-input.png";link.download=r.name+"-input.png";link.textContent="Download test input";$("caption").append(" ",link)}
 for(const key of custom?['pred']:['truth','pred']){
   const src=custom?r.out:r.name+'-'+key+'.png'
   if(!over){$(key).src=src;continue}
   const im=new Image(),m=new Image()
   im.src=$('original').src;m.src=src
   await Promise.all([im.decode(),m.decode()])
   if(version!==rev)return
   const c=canvas(),ctx=c.getContext('2d')
   ctx.drawImage(m,0,0)
   const mask=ctx.getImageData(0,0,128,128).data
   ctx.drawImage(im,0,0,128,128)
   ctx.fillStyle='rgba(0,242,205,.57)'
   for(let i=0;i<16384;i++)if(mask[4*i])ctx.fillRect(i%128,i>>7,1,1)
   $(key).src=c.toDataURL()
 }
 if(over)$('caption').firstChild.textContent=$('caption').firstChild.textContent.replace('White pixels','Teal regions')
}
function select(i){
 if(!rows.length)return
 idx=(i+rows.length)%rows.length;custom=null
 const strip=$('strip')
 ;[...strip.children].forEach((b,j)=>b.setAttribute('aria-pressed',j===idx))
 const box=strip.children[idx].getBoundingClientRect(),parent=strip.getBoundingClientRect()
 if(box.left<parent.left||box.right>parent.right)strip.scrollLeft+=box.left-parent.left-parent.width/2+box.width/2
 render()
}
$('prev').onclick=()=>select(idx-1)
$('next').onclick=()=>select(idx+1)
$('mask').onclick=()=>{over=false;render()}
$('overlay').onclick=()=>{over=true;render()}
$('upload').onclick=()=>$('file').click()
$('file').onchange=async e=>{
 const file=e.target.files[0];if(!file)return
 e.target.value=''
 const btn=$('upload'),label=btn.innerHTML
 btn.disabled=true;btn.textContent='Predicting…'
 try{
 const im=await createImageBitmap(file),c=canvas(),ctx=c.getContext('2d')
 ctx.imageSmoothingQuality='high';ctx.drawImage(im,0,0,128,128);im.close()
 const src=c.toDataURL(),img=ctx.getImageData(0,0,128,128),pixels=new Float32Array(49152)
 for(let i=0;i<pixels.length;i++)pixels[i]=img.data[i+Math.floor(i/3)]/255
 worker??=new Worker('worker.js')
 const prob=await new Promise((ok,fail)=>{worker.onmessage=e=>e.data?ok(e.data):fail();worker.onerror=fail;worker.postMessage(pixels)})
 for(let i=0;i<16384;i++){img.data.fill(prob[i]>=.5?255:0,4*i,4*i+3);img.data[4*i+3]=255}
 ctx.putImageData(img,0,0)
 custom={src,name:file.name,out:c.toDataURL()}
 for(const b of $('strip').children)b.setAttribute('aria-pressed',false)
 await render()
 }catch{worker?.terminate();worker=null;alert('Could not process this image. Check your connection and try a JPEG or PNG.')}
 finally{btn.disabled=false;btn.innerHTML=label}
}
function report({loss,val,overall:r}){
 $('summary').innerHTML=scores(r)
 $('analysis').textContent='Across all 425,984 test pixels, '+pct(1-(r.tp+r.fn)/425984)+' were background. Predicting only background would already achieve that accuracy while missing every pedestrian. Dice measures twice the overlap divided by the combined mask sizes. IoU divides overlap by the union. At 0.5, the model missed '+r.fn.toLocaleString()+' pedestrian pixels and added '+r.fp.toLocaleString()+' false positives. '+(r.fn>r.fp?'Missed foreground was the larger source of error.':'Extra foreground was the larger source of error.')
 const x=i=>53+39*i,y=v=>235-350*v
 let svg='<svg viewBox="0 0 820 270" role="img" aria-label="Training and validation loss by epoch" font-size="14" fill="#53617b">'
 for(let i=0;i<=6;i++)svg+='<path stroke="#e0e6f0" d="M53 '+y(i/10)+'H794"/><text x="12" y="'+(y(i/10)+5)+'">'+(i/10).toFixed(1)+'</text>'
 loss.forEach((v,i)=>svg+='<text x="'+x(i)+'" y="258" text-anchor="middle">'+(i+1)+'</text>')
 ;[loss,val].forEach((a,k)=>{
 const color=k?'#c55712':'#2855df'
 svg+='<polyline fill="none" stroke="'+color+'" stroke-width="3" points="'+a.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>'
 a.forEach((v,i)=>svg+='<circle fill="'+color+'" cx="'+x(i)+'" cy="'+y(v)+'" r="4"><title>Epoch '+(i+1)+' · '+v.toFixed(5)+'</title></circle>')
 })
 $('chart').innerHTML=svg+'</svg>'
 const best=val.indexOf(Math.min(...val))
 $('epoch').textContent='Epoch '+(best+1)+' had the lowest validation loss ('+val[best].toFixed(4)+'). Training loss at that epoch was '+loss[best].toFixed(4)+'.'
}
fetch('results.json').then(r=>r.json()).then(data=>{
 rows=data.rows
 rows.forEach((r,i)=>{
 const b=document.createElement('button')
 b.innerHTML='<img src="'+r.name+'.jpg" alt="'+r.name+'">'
 b.onclick=()=>select(i);$('strip').append(b)
 $('gallery').insertAdjacentHTML('beforeend','<figure><div class="trio">'+['Original image','Ground truth','U-Net prediction'].map((label,j)=>'<div>'+label+'<img loading="lazy" alt="'+label+' for '+r.name+'" src="'+r.name+['.jpg','-truth.png','-pred.png'][j]+'"></div>').join('')+'</div><figcaption>'+r.name+' · Dice '+pct(r.dice)+' · IoU '+pct(r.iou)+' · '+r.fn+' missed pixels · '+r.fp+' false positives</figcaption></figure>')
 })
 select(0);report(data)
}).catch(()=>$('caption').textContent='Unable to load the test results. Please refresh the page.')
