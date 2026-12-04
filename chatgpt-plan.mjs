import {createChatGPT} from '@siwc/local';
import {execFileSync} from 'node:child_process';
import {existsSync} from 'node:fs';
import {dirname,join} from 'node:path';
import {homedir} from 'node:os';
import {fileURLToPath} from 'node:url';

const keyTool=join(dirname(fileURLToPath(import.meta.url)),'PlanKey');
const vault=(mode,data)=>execFileSync(keyTool,[mode],{input:data,stdio:['pipe','pipe','pipe']});
const client=createChatGPT({
  appName:'Hangar Robotique',appId:'local.hangar-robotique',redirectPort:0,sendHostId:true,
  storageDir:join(homedir(),'Library','Application Support','Hangar Robotique','ChatGPT'),
  openBrowser:url=>{execFileSync('/usr/bin/open',[url],{stdio:'ignore'});},
  credentialEncryption:{id:'mac-keychain-aes-gcm-v1',isAvailable:()=>existsSync(keyTool),
    encrypt:text=>vault('seal',text),decrypt:bytes=>vault('open',bytes).toString('utf8')}
});
async function run(command){
  if(command==='login'){
    const state=await client.getSession();
    return client.signIn({reconsent:state.status==='connected'&&!state.sharing,...(state.profileId?{profileId:state.profileId}:{})});
  }
  if(command==='logout'){await client.disconnect();return client.getSession();}
  const session=await client.getSession();
  if(command==='status')return {status:session.status,sharing:session.sharing};
  if(command!=='infer')throw new Error('Commande inconnue.');
  if(!session.sharing)throw new Error('Ouvre Machines et réglages → Continuer avec ChatGPT et autorise l’utilisation de ton abonnement.');
  const chunks=[];
  for await (const chunk of process.stdin)chunks.push(chunk);
  const {packet,rules,schema,preferred,explicit}=JSON.parse(Buffer.concat(chunks).toString('utf8'));
  const models=await client.listModels();
  const model=[preferred,'gpt-6.2','gpt-6.1','gpt-6','gpt-5.5'].find(id=>models.some(m=>m.slug===id))??models[0]?.slug;
  if(!model)throw new Error('Aucun modèle disponible pour cette connexion ChatGPT.');
  if (explicit && model !== preferred) throw new Error('Modèle ChatGPT indisponible pour ce compte · ' + preferred);
  const answer=await client.streamResponse({model,input:JSON.stringify(packet),instructions:rules+'\nReturn exactly one JSON object matching this schema. '+JSON.stringify(schema)});
  const plan=JSON.parse(answer.text.trim());
  return {...plan,model};
}
try{
  const result=await run(process.argv[2]);
  if(process.argv[2]==='login'||process.argv[2]==='logout'){
    console.log(JSON.stringify({sharing:result.sharing,status:result.status}));
  }else console.log(JSON.stringify(result));
}catch(error){
  console.error(error instanceof SyntaxError?'Réponse ChatGPT illisible. Relance la consigne.':error.message);
  process.exitCode=1;
}
