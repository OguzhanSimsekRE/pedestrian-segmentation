// Kernel layout matches Keras Conv2D (HWIO) and Conv2DTranspose (HWOI).
function unpack(tf,shapes,data){
 let offset=0
 return shapes.map(shape=>{
   const begin=offset
   offset+=shape.reduce((a,b)=>a*b,1)
   return tf.tensor(data.subarray(begin,offset),shape)
 })
}
function predict(tf,w,pixels){
 return tf.tidy(()=>{
   let x=tf.tensor4d(pixels,[1,128,128,3]),i=0
   const skip=[]
   function block(){
    for(let k=0;k<2;k++) x=tf.relu(tf.add(tf.conv2d(x,w[i++],1,'same'),w[i++]))
   }
   for(let j=0;j<4;j++){block();skip.push(x);x=tf.maxPool(x,2,2,'valid')}
   block()
   for(let j=38;j<46;j+=2){
    const c=skip.pop()
    x=tf.add(tf.conv2dTranspose(x,w[j],c.shape,2,'same'),w[j+1])
    x=tf.concat([x,c],3)
    block()
   }
   return tf.sigmoid(tf.add(tf.conv2d(x,w[36],1,'same'),w[37]))
 })
}
if(typeof module!=='undefined')module.exports={unpack,predict}
