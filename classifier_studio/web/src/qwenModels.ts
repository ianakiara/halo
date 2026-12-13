export type Recipe="words"|"classifier"
export type Model={
  id:string;title:string;correct?:number;n?:number;labels:string[]
  fingerprint:string|null;recipe?:Recipe
}

// Older services used distinct prefixes for built-in and personal tag-word adapters.
export function recipeFor(m:Pick<Model,"id"|"recipe">):Recipe{
  return m.recipe??(/^(sft-|word-)/.test(m.id)?"words":"classifier")
}
export const recipeName=(r:Recipe)=>r==="words"?"Tag words":"Classifier head"

export function demoAdapter(params:URLSearchParams,n:number,recipe:Recipe){
  const words=recipe==="words"
  if(params.get("batch")==="starter"&&n===20)return words?"sft-public20":"starter20"
  if(params.get("batch")==="reviewed"&&n===22)return words?"sft-reviewed22":"reviewed22"
  if(params.get("example")==="44"&&n===44)return words?"sft-import44":"direct"
  if(params.get("example")==="46"&&n===46)return words?"sft-import46":"practice"
}

export function chooseAdapter(models:Model[],fingerprint:string,selection:string|null,
                              recipe:Recipe,expected?:string){
  // null requests a recommendation. An empty string requires a deliberate choice.
  if(selection!==null)return models.find(m=>m.id===selection)
  if(!fingerprint)return
  const matches=models.filter(m=>m.fingerprint===fingerprint&&recipeFor(m)===recipe)
  if(expected)return matches.find(m=>m.id===expected)
  if(matches.length===1)return matches[0]
}

export function matchingRuns(models:Model[],fingerprint:string,recipe:Recipe){
  return models.filter(m=>m.fingerprint===fingerprint&&recipeFor(m)===recipe)
}
