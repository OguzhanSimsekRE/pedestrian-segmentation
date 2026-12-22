importScripts('tf.min.js','network.js')
let weights
onmessage=async({data})=>{
 try{
 if(!weights){
   await tf.setBackend('cpu')
   const shapes=await (await fetch('shapes.json')).json()
   const chunks=await Promise.all([0,1,2,3].map(async i=>(await fetch('weights'+i+'.bin')).arrayBuffer()))
   weights=unpack(tf,shapes,new Float32Array(await new Blob(chunks).arrayBuffer()))
 }
 const result=predict(tf,weights,data)
 postMessage(await result.data())
 result.dispose()
 }catch(e){postMessage(null)}
}
