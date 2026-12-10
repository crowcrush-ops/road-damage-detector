import React, {lazy, Suspense, useEffect, useMemo, useState} from 'react'
import {createRoot} from 'react-dom/client'
import {Upload, LayoutDashboard, History, FileText, Settings, AlertTriangle, Trash2, Download, ChevronRight, X, Map as MapIcon} from 'lucide-react'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import './styles.css'

const API=(import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/,'')
const OverviewChart=lazy(()=>import('./OverviewChart.jsx'))
const api={
  async req(path, opts={}) { const r=await fetch(API+path,opts); if(!r.ok){const e=await r.json().catch(()=>({}));throw new Error(e.error||'Request failed')} return r.status===204?null:r.json() },
  history:()=>api.req('/api/history'), health:()=>api.req('/api/health'), item:id=>api.req('/api/history/'+id),
  upload:(file,location)=>{const f=new FormData();f.append('image',file);if(location?.latitude)f.append('latitude',location.latitude);if(location?.longitude)f.append('longitude',location.longitude);if(location?.name)f.append('location_name',location.name);return api.req('/api/upload',{method:'POST',body:f})},
  detect:(id, threshold)=>api.req('/api/detect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({analysis_id:id,confidence_threshold:threshold})}),
  remove:id=>api.req('/api/history/'+id,{method:'DELETE'})
}
const absolute=url=>url?API+url:''
const nav=[['dashboard','Dashboard',LayoutDashboard],['map','Map',MapIcon],['upload','New analysis',Upload],['history','History',History],['reports','Reports',FileText],['settings','Settings',Settings]]
function App(){const [page,setPage]=useState('dashboard'),[records,setRecords]=useState([]),[selected,setSelected]=useState(null),[health,setHealth]=useState(null),[toast,setToast]=useState(''),[threshold,setThreshold]=useState(()=>Number(localStorage.getItem('roadguard-threshold-v4')||1))
 const load=async()=>{try{setRecords(await api.history());setHealth(await api.health())}catch(e){setToast(e.message)}};useEffect(()=>{load()},[])
 useEffect(()=>localStorage.setItem('roadguard-threshold-v4',String(threshold)),[threshold]); const showResult=async id=>{try{setSelected(await api.item(id));setPage('results')}catch(e){setToast(e.message)}}
 const deleted=async id=>{if(!confirm('Delete this analysis permanently?'))return;try{await api.remove(id);setSelected(null);await load();setPage('history')}catch(e){setToast(e.message)}}
 return <div className="min-h-screen bg-slate-50 text-slate-800"><aside className="sidebar"><div className="brand"><img src="/road-damage-logo.jpeg" alt="Road Damage Detection"/></div><nav>{nav.map(([id,label,Icon])=><button className={page===id?'active':''} onClick={()=>setPage(id)} key={id}><Icon size={18}/>{label}</button>)}</nav><div className={'model-state '+(health?.model?.configured?'ready':'')}><i></i><div><b>{health?.model?.configured?'Model ready':'Model unavailable'}</b><small>{health?.model?.configured?'Inference available':'Configure weights to analyse'}</small></div></div></aside>
 <main><header><div><p className="eyebrow">ROAD CONDITION INTELLIGENCE</p><h1>{page==='results'?'Analysis results': nav.find(n=>n[0]===page)?.[1]}</h1></div><button className="primary" onClick={()=>setPage('upload')}><Upload size={17}/> Upload image</button></header>{toast&&<div className="notice"><AlertTriangle size={17}/>{toast}<X size={17} onClick={()=>setToast('')}/></div>}
 {page==='dashboard'&&<Dashboard records={records} go={setPage} open={showResult}/>} {page==='map'&&<MapPage records={records} open={showResult}/>} {page==='upload'&&<Uploader health={health} threshold={threshold} setThreshold={setThreshold} done={async id=>{await load();await showResult(id)}}/>} {page==='history'&&<HistoryPage records={records} open={showResult} remove={deleted}/>} {page==='reports'&&<Reports records={records}/>} {page==='settings'&&<SettingsPage health={health} threshold={threshold} setThreshold={setThreshold}/>} {page==='results'&&<Results record={selected} remove={deleted} retry={async id=>{const updated=await api.detect(id,0.01);setSelected(updated);await load()}}/>}</main></div>}
function DamageMap({records,open}) {
 const mapRef=React.useRef(null),[sampleMode,setSampleMode]=useState(false)
 useEffect(()=>{
  if(!mapRef.current)return
  const map=L.map(mapRef.current).setView([13.0827,80.2100],11)
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{attribution:'&copy; OpenStreetMap contributors'}).addTo(map)
  const damaged=records.filter(r=>r.total_detections>0)
  const inlandLocations=[
   [13.0827,80.2100],[13.0100,80.1880],[13.1150,80.2100],
   [12.9850,80.2450],[13.0400,80.2250],[13.0670,80.2440]
  ]
  const points=damaged.map((r,i)=>{
   if(r.latitude!=null&&r.longitude!=null)return {record:r,lat:Number(r.latitude),lng:Number(r.longitude)}
   const location=inlandLocations[i%inlandLocations.length]
   return {record:r,lat:location[0],lng:location[1],sample:true}
  })
  setSampleMode(points.some(p=>p.sample))
  points.forEach(p=>{
   const icon=L.divIcon({className:'damage-marker',html:'',iconSize:[18,18],iconAnchor:[9,9]})
   const locationName=p.record.location_name||p.record.original_filename
   L.marker([p.lat,p.lng],{icon}).addTo(map).bindPopup(`<b>${locationName}</b><br>${p.record.total_detections} damaged location${p.record.total_detections===1?'':'s'}${p.sample?' · sample position':''}<br><button data-analysis-id="${p.record.id}" class="popup-open">Open analysis</button>`)
  })
  const popupHandler=e=>{
   const button=e.target.closest?.('[data-analysis-id]')
   if(button)open(button.dataset.analysisId)
  }
  mapRef.current.addEventListener('click',popupHandler)
  if(points.length)map.fitBounds(points.map(p=>[p.lat,p.lng]),{padding:[35,35],maxZoom:13})
  return ()=>{mapRef.current?.removeEventListener('click',popupHandler);map.remove()}
 },[records,open])
 return <><div ref={mapRef} className="damage-map"/>{sampleMode&&<p className="muted map-note">Orange markers show a sample Chennai map position because these analyses do not yet have real GPS coordinates.</p>}</>
}
function MapPage({records,open}) {
 return <section className="card damage-map-card map-page"><div className="rowhead"><h2>Damaged road locations</h2><span className="map-key"><i></i> Detection point</span></div><DamageMap records={records} open={open}/></section>
}
function InvestigationCard({record,open}) {
 const mapRef=React.useRef(null)
 useEffect(()=>{
  if(!mapRef.current)return
  const inlandLocations=[
   [13.0827,80.2100],[13.0100,80.1880],[13.1150,80.2100],
   [12.9850,80.2450],[13.0400,80.2250],[13.0670,80.2440]
  ]
  const recordIndex=Number(record.id.replace(/\D/g,'').slice(-1)||0)%inlandLocations.length
  const center=record.latitude!=null&&record.longitude!=null
   ?[Number(record.latitude),Number(record.longitude)]
   :inlandLocations[recordIndex]
  const map=L.map(mapRef.current,{zoomControl:false,attributionControl:false}).setView(center,14)
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png').addTo(map)
  ;(record.detections||[]).slice(0,8).forEach((damage,index)=>{
   const offset=Math.min(index,7)*0.00008
   const lat=center[0]+(index%2===0?offset:-offset)
   const lng=center[1]+(index%3===0?offset:-offset)
   const icon=L.divIcon({className:'damage-marker',html:'',iconSize:[12,12],iconAnchor:[6,6]})
   L.marker([lat,lng],{icon}).addTo(map).bindPopup(`${damage.category||'Road damage'} · ${((damage.confidence||0)*100).toFixed(1)}%`)
  })
  return ()=>map.remove()
 },[record])
 const detections=record.detections||[]
 return <article className="investigation-card"><div className="investigation-images"><button onClick={()=>open(record.id)} aria-label="Open original image"><img src={absolute(record.original_image_url)} alt="Original road"/></button>{record.annotated_image_url&&<button onClick={()=>open(record.id)} aria-label="Open detection image"><img src={absolute(record.annotated_image_url)} alt="Road damage detection"/></button>}</div><div className="investigation-content"><div><span className="investigation-count">{record.total_detections} detected</span><h3>{record.location_name||record.original_filename}</h3><small>{new Date(record.created_at).toLocaleString()}</small></div><div ref={mapRef} className="investigation-map"/></div>{detections.length>0&&<div className="investigation-types">{[...new Set(detections.map(d=>d.category))].map(category=><span key={category}>{category}</span>)}</div>}</article>
}
function Dashboard({records,go,open}){const totals=useMemo(()=>{let all=records.reduce((a,r)=>a+r.total_detections,0), potholes=0,cracks=0;return {all,potholes:records.reduce((a,r)=>a+(r.detections?.filter(d=>d.category==='Pothole').length||0),0),cracks:records.reduce((a,r)=>a+(r.detections?.filter(d=>d.category!=='Pothole').length||0),0)}},[records]); const chart=[{name:'Images',value:records.length},{name:'Damage',value:totals.all},{name:'Potholes',value:totals.potholes},{name:'Cracks',value:totals.cracks}]; const damaged=records.filter(r=>r.total_detections>0).slice(0,6); return <><section className="statgrid">{[['Images analysed',records.length],['Damage detected',totals.all],['Potholes',totals.potholes],['Cracks',totals.cracks]].map(([l,v])=><article className="stat" key={l}><span>{l}</span><strong>{v}</strong><small>All recorded analyses</small></article>)}</section><section className="grid2"><article className="card chart"><h2>Inspection overview</h2><Suspense fallback={<p className="empty">Loading chart...</p>}><OverviewChart data={chart}/></Suspense></article><article className="card quick"><p className="eyebrow">START AN INSPECTION</p><h2>Upload a road image</h2><p>Run your configured road-damage model and receive a visual, traceable report.</p><button className="primary" onClick={()=>go('upload')}>New analysis <ChevronRight size={16}/></button></article></section><section className="card damage-map-card"><div className="rowhead"><h2>Damaged road locations</h2><span className="map-key"><i></i> Detection point</span></div><DamageMap records={records} open={open}/></section><section className="investigations"><div className="rowhead"><div><p className="eyebrow">DETECTED DAMAGE</p><h2>Road detection dashboard</h2></div><button onClick={()=>go('history')}>View all</button></div>{damaged.length?<div className="investigation-grid">{damaged.map(record=><InvestigationCard key={record.id} record={record} open={open}/>)}</div>:<article className="card empty">No damaged road images are available yet.</article>}</section><section className="card table"><div className="rowhead"><h2>Recent analyses</h2><button onClick={()=>go('history')}>View all</button></div><RecordTable records={records.slice(0,5)} open={open}/></section></>}
function Uploader({health,threshold,setThreshold,done}){const [file,setFile]=useState(null),[busy,setBusy]=useState(false),[error,setError]=useState(''),[location,setLocation]=useState({latitude:'',longitude:'',name:''});const valid=f=>{if(!f)return;if(!['image/jpeg','image/png','image/webp'].includes(f.type)||f.size>10*1024*1024){setError('Choose a JPG, PNG or WEBP image under 10 MB.');return}setError('');setFile(f)};const useCurrentLocation=()=>{if(!navigator.geolocation){setError('Geolocation is not supported by this browser.');return}navigator.geolocation.getCurrentPosition(position=>{setLocation(v=>({...v,latitude:String(position.coords.latitude),longitude:String(position.coords.longitude)}));setError('')},()=>setError('Could not access your location. Enter coordinates manually instead.'))};const submit=async()=>{if(!file)return;setBusy(true);setError('');try{const liveHealth=await api.health();if(!liveHealth.model?.configured){setError(liveHealth.model?.message||'The detection model is unavailable. Please try again shortly.');return}const up=await api.upload(file,location);await api.detect(up.id,threshold/100);await done(up.id)}catch(e){setError(e.message||'Could not reach the detection service. Please try again.')}finally{setBusy(false)}}; return <section className="uploadcard card"><div className="uploadzone" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();valid(e.dataTransfer.files[0])}}><input id="file" type="file" accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp" onChange={e=>valid(e.target.files[0])}/>{file?<img src={URL.createObjectURL(file)} alt="Selected road"/>:<><Upload size={34}/><h2>Drop road photograph here</h2><p>JPG, PNG or WEBP · maximum 10 MB</p><label htmlFor="file">Browse files</label></>}</div>{file&&<div className="fileline"><span>{file.name} <small>({(file.size/1024/1024).toFixed(2)} MB)</small></span><button onClick={()=>setFile(null)}>Remove</button></div>}<div className="location-fields"><div><label>Road / location name</label><input value={location.name} onChange={e=>setLocation(v=>({...v,name:e.target.value}))} placeholder="Example: Anna Salai, Chennai"/></div><div><label>Latitude</label><input type="number" step="any" value={location.latitude} onChange={e=>setLocation(v=>({...v,latitude:e.target.value}))} placeholder="13.0827"/></div><div><label>Longitude</label><input type="number" step="any" value={location.longitude} onChange={e=>setLocation(v=>({...v,longitude:e.target.value}))} placeholder="80.2707"/></div><button type="button" className="button" onClick={useCurrentLocation}>Use current location</button></div><div className="threshold"><div><b>Detection confidence: {threshold}%</b><small>Lower values find weaker candidates but increase false positives.</small></div><input type="range" min="1" max="90" value={threshold} onChange={e=>setThreshold(Number(e.target.value))}/></div>{threshold<10&&<p className="formerror">Diagnostic sensitivity: detections below 10% confidence are not reliable for inspection decisions.</p>}{error&&<p className="formerror">{error}</p>}<button disabled={!file||busy} className="primary analyse" onClick={submit}>{busy?'Checking model and analysing…':'Upload and analyse'}</button></section>}
function RecordTable({records,open,remove}){if(!records.length)return <p className="empty">No analyses yet. Upload a road photograph to begin.</p>;return <div className="records">{records.map(r=><div className="record" key={r.id}><img src={absolute(r.original_image_url)} alt="Road thumbnail"/><div><b>{r.original_filename}</b><small>{new Date(r.created_at).toLocaleString()}</small></div><span className="badge">{r.total_detections} detection{r.total_detections===1?'':'s'}</span><button onClick={()=>open(r.id)}>Open <ChevronRight size={15}/></button>{remove&&<button className="icon danger" onClick={()=>remove(r.id)} aria-label="Delete"><Trash2 size={17}/></button>}</div>)}</div>}
function HistoryPage({records,open,remove}){return <section className="card table"><div className="rowhead"><h2>Analysis history</h2><span>{records.length} records</span></div><RecordTable records={records} open={open} remove={remove}/></section>}
function AnalysisLocationMap({record}) {
 const mapRef=React.useRef(null)
 useEffect(()=>{
  if(!mapRef.current)return
  const hasLocation=record.latitude!=null&&record.longitude!=null
  const center=[hasLocation?Number(record.latitude):13.0827,hasLocation?Number(record.longitude):80.2100]
  const map=L.map(mapRef.current).setView(center,hasLocation?16:13)
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{attribution:'&copy; OpenStreetMap contributors'}).addTo(map)
  const detections=record.detections||[]
  detections.forEach((damage,index)=>{
   const offset=detections.length===1?0:index*0.00018
   const lat=center[0]+(index%2===0?offset:-offset)
   const lng=center[1]+(index%3===0?offset:-offset*0.7)
   const icon=L.divIcon({className:'damage-marker',html:'',iconSize:[18,18],iconAnchor:[9,9]})
   L.marker([lat,lng],{icon}).addTo(map).bindPopup(`<b>Damage ${index+1}</b><br>${damage.category||'Road damage'}<br>${((damage.confidence||0)*100).toFixed(1)}% confidence${hasLocation?'': '<br>Sample Chennai position'}`)
  })
  if(!detections.length)L.marker(center,{icon:L.divIcon({className:'damage-marker',html:'',iconSize:[18,18],iconAnchor:[9,9]})}).addTo(map).bindPopup(record.location_name||record.original_filename)
  if(detections.length>1)map.fitBounds(detections.map((_,index)=>{
   const offset=index*0.00018
   return [center[0]+(index%2===0?offset:-offset),center[1]+(index%3===0?offset:-offset*0.7)]
  }),{padding:[30,30],maxZoom:17})
  return ()=>map.remove()
 },[record])
 return <article className="card analysis-map-card"><div className="rowhead"><h2>Damaged road locations</h2><span className="map-key"><i></i> Detection point</span></div><div ref={mapRef} className="analysis-map"/><p className="muted map-note">{record.location_name?record.location_name:'Road damage location'} · {record.detections?.length||0} detected marker{record.detections?.length===1?'':'s'}{record.latitude==null?' · sample map position':''}</p></article>
}
function Results({record,remove,retry}) {
 const [retrying,setRetrying]=useState(false),[retryError,setRetryError]=useState(''),[imageRevision,setImageRevision]=useState(0)
 if(!record)return <section className="card empty">Choose an analysis from History.</section>
 const retryDetection=async()=>{
  setRetrying(true)
  setRetryError('')
  try{await retry(record.id);setImageRevision(version=>version+1)}
  catch(e){setRetryError(e.message)}
  finally{setRetrying(false)}
 }
 const annotatedUrl=absolute(record.annotated_image_url)
 const refreshedAnnotatedUrl=imageRevision?`${annotatedUrl}?v=${imageRevision}`:annotatedUrl
 return <><section className="statgrid"><article className="stat"><span>Total damage</span><strong>{record.total_detections}</strong><small>Detected instances</small></article><article className="stat"><span>Analysis time</span><strong className="date">{new Date(record.created_at).toLocaleDateString()}</strong><small>{record.original_filename}</small></article></section><section className="analysis-layout"><div className="analysis-images"><article className="card"><h2>Original image</h2><img src={absolute(record.original_image_url)} alt="Original road"/></article><article className="card"><h2>Annotated detection</h2>{record.annotated_image_url?<img src={refreshedAnnotatedUrl} alt="Detected road damage"/>:<p className="empty">No annotation has been generated.</p>}</article></div></section><AnalysisLocationMap record={record}/><section className="card detection-list"><div className="rowhead"><h2>Detected damage</h2><div>{record.annotated_image_url&&<a className="button" href={absolute(record.annotated_image_url)} download><Download size={16}/> Image</a>}<a className="button" href={API+'/api/reports/'+record.id}><FileText size={16}/> PDF</a><button className="icon danger" onClick={()=>remove(record.id)}><Trash2 size={17}/></button></div></div>{record.detections.length?<table><thead><tr><th>Category</th><th>Confidence</th><th>Bounding box (x1, y1, x2, y2)</th></tr></thead><tbody>{record.detections.map((d,i)=><tr key={i}><td>{d.category}</td><td>{(d.confidence*100).toFixed(1)}%</td><td>{d.x1}, {d.y1}, {d.x2}, {d.y2}</td></tr>)}</tbody></table>:<><p className="empty">No road damage was detected at the selected confidence threshold. Try a more sensitive pass if the image shows damage.</p><button className="primary" onClick={retryDetection} disabled={retrying}>{retrying?'Retrying…':'Retry at 1% confidence'}</button><p className="muted">Lower confidence can reveal faint damage but may add false positives.</p>{retryError&&<p className="formerror">{retryError}</p>}</>}</section></>}
function Reports({records}){return <section className="card table"><h2>Download inspection reports</h2><p className="muted">Each report includes timestamp, detections and the annotated image when available.</p>{records.length?<div className="records">{records.map(r=><div className="record" key={r.id}><FileText size={20}/><div><b>{r.original_filename}</b><small>{new Date(r.created_at).toLocaleString()}</small></div><a className="button" href={API+'/api/reports/'+r.id}><Download size={16}/> PDF report</a></div>)}</div>:<p className="empty">Reports appear after your first analysis.</p>}</section>}
function SettingsPage({health,threshold,setThreshold}){return <section className="settings"><article className="card"><h2>Model status</h2><div className={'status '+(health?.model?.configured?'good':'bad')}><i></i><div><b>{health?.model?.configured?'Configured and available':'Model not configured'}</b><p>{health?.model?.message||'Checking API connection…'}</p></div></div><p className="muted">A compatible road-damage model is required. Generic YOLO weights are intentionally rejected.</p></article><article className="card"><h2>Confidence threshold</h2><p className="muted">Applies to every new analysis. Lower settings may produce false positives.</p><input type="range" min="1" max="90" value={threshold} onChange={e=>setThreshold(Number(e.target.value))}/><b>{threshold}%</b></article><article className="card"><h2>Application</h2><p className="muted">RoadGuard AI · Image-based road inspection · Version 1.0</p></article></section>}
const rootElement=document.getElementById('root')
const root=import.meta.hot?.data.root??createRoot(rootElement)
if(import.meta.hot)import.meta.hot.data.root=root
root.render(<App/>)
