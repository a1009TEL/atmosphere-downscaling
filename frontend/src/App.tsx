import { useEffect, useState } from 'react';
import { Activity, ArrowRight, BarChart3, CheckCircle2, ChevronRight, CloudUpload, Database, Download, FileCheck2, FileWarning, Gauge, Layers3, Map, Menu, RefreshCw, Workflow, X } from 'lucide-react';

const API = 'http://localhost:8000';
type Artifact = { path: string; label: string; exists: boolean };
type View = 'home' | 'dashboard' | 'pipeline' | 'maps';
type Stage = { id: string; title: string; subtitle: string; size: string; tone: string };
const stages: Stage[] = [
  { id: 'gfs', title: 'GFS input', subtitle: 'Pronóstico global original', size: '17 × 13', tone: 'slate' },
  { id: 'interp', title: 'Interpolación bilineal', subtitle: 'Rejilla de alta resolución', size: '70 × 35', tone: 'blue' },
  { id: 'bias', title: 'Borrador corregido', subtitle: 'GFS interpolado + sesgo', size: '70 × 35', tone: 'teal' },
  { id: 'team', title: 'Modelo del equipo', subtitle: '5 recetas × 3 semillas', size: '70 × 35', tone: 'green' },
  { id: 'prime', title: 'PucpPandaPrime', subtitle: '7 variantes × 3 semillas + 2 Ridge', size: '70 × 35', tone: 'violet' },
  { id: 'final', title: 'Mezcla final', subtitle: '0.6 × Equipo + 0.4 × Prime', size: '70 × 35', tone: 'dark' },
  { id: 'delta', title: 'Corrección δ', subtitle: 'Sesgo reciente calibrado', size: '70 × 35', tone: 'amber' },
];
const vars = [
  { id: 'RH', name: 'Humedad relativa', unit: '%' },
  { id: 'T', name: 'Temperatura', unit: 'K' },
  { id: 'U', name: 'Viento zonal', unit: 'm/s' },
  { id: 'V', name: 'Viento meridional', unit: 'm/s' },
];

function App() {
  const [view, setView] = useState<View>('home');
  const [mode, setMode] = useState<'historical' | 'upload'>('historical');
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [health, setHealth] = useState<any>(null);
  const [history, setHistory] = useState<any[]>([]);
  const [stage, setStage] = useState('final');
  const [variable, setVariable] = useState('RH');
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [date, setDate] = useState('2024-07-02');
  const [hour, setHour] = useState('18');
  const [showArtifacts, setShowArtifacts] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [mobileNav, setMobileNav] = useState(false);

  async function refresh() {
    try {
      const [a, h, d] = await Promise.all([fetch(`${API}/api/artifacts`), fetch(`${API}/api/health`), fetch(`${API}/api/historical`)]);
      const aj = await a.json(), hj = await h.json(), dj = await d.json();
      setArtifacts(aj.artifacts || []); setHealth(hj); setHistory(dj.files || []);
    } catch { setMessage('No se pudo conectar con el backend. Inicia FastAPI en el puerto 8000.'); }
  }
  useEffect(() => { refresh() }, []);
  const ready = !!health?.inference_ready;

  async function submit() {
    if (!file) { setMessage('Selecciona un archivo GFS primero.'); return }
    setBusy(true); setMessage(''); setResult(null); setStage('gfs');
    try {
      const fd = new FormData(); fd.append('file', file);
      const r = await fetch(`${API}/api/predict/upload`, { method: 'POST', body: fd });
      const j = await r.json(); if (!r.ok) throw new Error(j.detail || 'La inferencia falló.');
      setResult(j); setStage('final'); setMessage(j.message || 'Inferencia completada con resultados reales.'); setView('maps'); await refresh();
    } catch (e) { setMessage(e instanceof Error ? e.message : 'No se pudo enviar el archivo. Verifica que FastAPI esté activo.') }
    finally { setBusy(false) }
  }
  async function runHistorical() {
    setBusy(true); setMessage('Ejecutando inferencia histórica…'); setResult(null); setStage('gfs');
    try {
      const r = await fetch(`${API}/api/predict/historical?date=${encodeURIComponent(date)}&hour=${encodeURIComponent(hour)}`, { method: 'POST' });
      const j = await r.json(); if (!r.ok) throw new Error(j.detail || 'La inferencia falló.');
      setResult(j); setStage('final'); setMessage(j.message || 'Inferencia histórica completada.'); setView('maps');
    } catch (e) { setMessage(e instanceof Error ? e.message : 'No se pudo ejecutar la inferencia histórica.') }
    finally { setBusy(false) }
  }
  function downloadCsv() {
    const grid = result?.stages?.final?.[0]; if (!grid) return;
    const stamp = `${date.replace(/-/g, '')}${hour.padStart(2, '0')}`;
    const lines = ['id,RH,T,U,V'];
    grid.forEach((row: number[][], r: number) => row.forEach((cell: number[], c: number) => lines.push(`${stamp}_${String(r).padStart(2, '0')}_${String(c).padStart(2, '0')},${cell.map(v => Number(v).toFixed(3)).join(',')}`)));
    const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/csv;charset=utf-8' }); const url = URL.createObjectURL(blob); const a = document.createElement('a');
    a.href = url; a.download = `pucpandas_${stamp}.csv`; a.click(); URL.revokeObjectURL(url);
  }
  async function runAllHistorical() {
    setBusy(true); setMessage('Procesando todos los días del test. La primera vez puede tardar…');
    try { const r = await fetch(`${API}/api/predict/historical/all`, { method: 'POST' }); const j = await r.json(); if (!r.ok) throw new Error(j.detail || 'No se pudo generar el CSV completo.'); const a = document.createElement('a'); a.href = `${API}${j.download}`; a.download = 'pucpandas_test_predictions.csv'; a.click(); setMessage(`CSV completo listo: ${j.hours} horas y ${j.rows} filas${j.cached ? ' (desde caché)' : ''}.`); }
    catch (e) { setMessage(e instanceof Error ? e.message : 'No se pudo generar el CSV completo.') } finally { setBusy(false) }
  }
  async function runSubmissionHistorical() {
    setBusy(true); setMessage('Generando submission Kaggle: horas 00, 03, 06…');
    try { const r = await fetch(`${API}/api/predict/historical/submission`, { method: 'POST' }); const j = await r.json(); if (!r.ok) throw new Error(j.detail || 'No se pudo generar el submission.'); const a = document.createElement('a'); a.href = `${API}${j.download}`; a.download = 'submission_pucpandas.csv'; a.click(); setMessage(`Submission listo: ${j.hours} horas y ${j.rows} filas${j.cached ? ' (desde caché)' : ''}.`); }
    catch (e) { setMessage(e instanceof Error ? e.message : 'No se pudo generar el submission.') } finally { setBusy(false) }
  }

  const selected = stages.find(s => s.id === stage)!;
  const stageKey: Record<string, string> = { gfs: 'gfs_interpolated', interp: 'gfs_interpolated', bias: 'ridge_general', team: 'team', prime: 'prime', final: 'final', delta: 'final' };
  const field: number[][] = result?.stages?.[stageKey[stage]]?.[0]?.map((row: any[]) => row.map((cell: any[]) => cell[vars.findIndex(v => v.id === variable)])) || [];
  const flatField = field.flat(); const lo = flatField.length ? Math.min(...flatField) : 0; const hi = flatField.length ? Math.max(...flatField) : 1;
  const colour = (value: number) => { const t = (value - lo) / ((hi - lo) || 1); return `hsl(${215 - 205 * t}, 84%, ${34 + 32 * t}%)`; };
  const navigate = (next: View) => { setView(next); setMobileNav(false); };
  const nav = [{ id: 'home' as View, label: 'Inicio', icon: Layers3 }, { id: 'dashboard' as View, label: 'Dashboard', icon: Gauge }, { id: 'pipeline' as View, label: 'Model pipeline', icon: Workflow }, { id: 'maps' as View, label: 'Weather maps', icon: Map }];
  const hasPrediction = !!result;

  const Header = ({ eyebrow, title, description }: { eyebrow: string; title: string; description: string }) => <header className="pageHeader"><div><span className="eyebrow">{eyebrow}</span><h1>{title}</h1><p>{description}</p></div><div className="headerActions"><span className={`liveBadge ${ready ? 'online' : ''}`}><span />{ready ? 'Engine online' : 'Setup required'}</span><button className="iconButton" onClick={refresh} aria-label="Refresh"><RefreshCw size={17} /></button></div></header>;

  return <div className="app">
    <aside className={`sidebar ${mobileNav ? 'open' : ''}`}>
      <div className="brand"><div className="brandIcon"><Activity size={20} /></div><div><b>PUCPandas</b><small>ATMOSPHERIC LAB</small></div><button className="closeNav" onClick={() => setMobileNav(false)}><X size={18} /></button></div>
      <div className="workspaceLabel">WORKSPACE</div>
      <nav>{nav.map(item => { const Icon = item.icon; return <button key={item.id} className={`nav ${view === item.id ? 'active' : ''}`} onClick={() => navigate(item.id)}><Icon size={17} /><span>{item.label}</span>{view === item.id && <ChevronRight size={14} className="navArrow" />}</button> })}</nav>
      <div className="sidebarRule" /><div className="sideMeta"><span className="miniLabel">REGION</span><b>Cordillera Blanca</b><small>Áncash · Perú</small></div>
      <div className="sideBottom"><div className={`serverDot ${ready ? 'ready' : ''}`} /><div><b>Inference engine</b><small>{ready ? 'Artifacts ready' : 'Waiting for artifacts'}</small></div></div>
    </aside>
    {mobileNav && <button className="navScrim" onClick={() => setMobileNav(false)} aria-label="Close navigation" />}
    <main>
      <div className="mobileTop"><button className="menuButton" onClick={() => setMobileNav(true)}><Menu size={19} /></button><b>PUCPandas</b><button className="iconButton" onClick={refresh}><RefreshCw size={16} /></button></div>
      {view === 'home' && <>
        <Header eyebrow="CORDILLERA BLANCA · PERÚ" title="Prediction studio" description="Del pronóstico global de 27 km al detalle atmosférico de 3 km." />
        <section className="heroStrip"><div className="heroIcon"><Activity size={25} /></div><div><span className="eyebrow">FROZEN MODEL · CUDA ENABLED</span><h2>Explore a verified forecast</h2><p>Usa los pesos finales de PUCPandas para inspeccionar mapas WRF, estadísticas y etapas de inferencia.</p></div><div className="heroStats"><div><b>27 → 3</b><small>km resolution</small></div><div><b>70 × 35</b><small>output grid</small></div></div></section>
        <section className="stats"><div className="stat"><span>INPUT RESOLUTION</span><b>27 km</b><small>GFS · 17 × 13</small></div><div className="stat"><span>OUTPUT RESOLUTION</span><b>3 km</b><small>WRF grid · 70 × 35</small></div><div className="stat"><span>OUTPUT VARIABLES</span><b>04</b><small>RH · T · U · V</small></div><div className="stat accentStat"><span>MODEL ARTIFACTS</span><b>{health ? `${health.artifacts_found}/${health.artifacts_total}` : '—'}</b><small>{ready ? 'All systems ready' : 'Files required'}</small></div></section>
        <section className="panel inputPanel"><div className="sectionHead"><div><span className="eyebrow">01 / FORECAST INPUT</span><h2>Choose your data source</h2><p className="muted">Selecciona una fecha histórica o carga un nuevo archivo GFS.</p></div><div className="modeSwitch"><button className={mode === 'historical' ? 'selected' : ''} onClick={() => setMode('historical')}><Database size={15} /> Historical</button><button className={mode === 'upload' ? 'selected' : ''} onClick={() => setMode('upload')}><CloudUpload size={15} /> Upload GFS</button></div></div>
          {mode === 'historical' ? <div className="forecastForm"><div className="dateFields"><label>Forecast date<input type="date" value={date} onChange={e => setDate(e.target.value)} /></label><label>UTC hour<select value={hour} onChange={e => setHour(e.target.value)}>{Array.from({ length: 24 }, (_, i) => <option key={i} value={String(i).padStart(2, '0')}>{String(i).padStart(2, '0')}:00 UTC</option>)}</select></label></div><div className="historyInfo"><div className="infoIcon"><Database size={18} /></div><div className="infoCopy"><b>{history.length} historical files found</b><small>{history.length ? 'Dataset listo para reproducir el notebook.' : 'Place inputs in data/historical/.'}</small></div><div className="forecastActions"><button className="primary" disabled={!history.length || busy} onClick={runHistorical}>{busy ? 'Infiriendo…' : 'Run daily forecast'} <ArrowRight size={15} /></button><button className="secondary" disabled={!history.length || busy} onClick={runAllHistorical}>{busy ? 'Procesando…' : 'Download all days'} <Download size={15} /></button><button className="secondary" disabled={!history.length || busy} onClick={runSubmissionHistorical}>{busy ? 'Generando…' : 'Every 3 hours'} <Download size={15} /></button></div></div></div>
            : <div className="uploadBox"><div className="uploadIcon"><CloudUpload size={27} /></div><input type="file" accept=".npz,.npy,.nc,.grib,.grb,.grb2" onChange={e => setFile(e.target.files?.[0] || null)} /><b>{file ? file.name : 'Drop or choose a GFS input file'}</b><small>NPZ, NPY, NetCDF or GRIB</small><button className="primary" disabled={!file || busy} onClick={submit}>{busy ? 'Checking…' : 'Validate input & run'} <ArrowRight size={15} /></button></div>}
          {message && <div className="notice"><FileWarning size={17} />{message}</div>}
          {!ready && <div className="warning"><FileWarning size={18} /><div><b>Inference is not ready</b><p>Faltan artefactos externos. La aplicación no generará valores ficticios.</p><button className="textButton" onClick={() => setShowArtifacts(!showArtifacts)}>{showArtifacts ? 'Hide artifact checklist' : 'View artifact checklist'} <ArrowRight size={14} /></button></div></div>}
          {showArtifacts && <div className="artifactList">{artifacts.map((a, index) => <div className="artifactRow" key={a.path ?? index}><span>{a.exists ? <FileCheck2 size={15} className="ok" /> : <FileWarning size={15} className="bad" />}{a.path}</span><small>{a.exists ? 'Found' : 'Missing'}</small></div>)}</div>}
        </section>
        <section className="quickGrid"><button className="quickCard" onClick={() => navigate('pipeline')}><span className="quickIcon blue"><Workflow size={19} /></span><span><b>Inspect model pipeline</b><small>7 processing stages</small></span><ChevronRight size={16} /></button><button className="quickCard" onClick={() => navigate('dashboard')}><span className="quickIcon mint"><BarChart3 size={19} /></span><span><b>Open forecast dashboard</b><small>Statistics and metrics</small></span><ChevronRight size={16} /></button><button className="quickCard" onClick={() => navigate('maps')}><span className="quickIcon violet"><Map size={19} /></span><span><b>Explore weather maps</b><small>{hasPrediction ? 'Prediction loaded' : 'Waiting for forecast'}</small></span><ChevronRight size={16} /></button></section>
      </>}
      {view === 'dashboard' && <><Header eyebrow="02 / DASHBOARD" title="Forecast dashboard" description="Una lectura compacta del pronóstico cargado y sus dimensiones." /><section className="dashboardTop"><div className="dashboardStatus"><div className="statusOrb"><Gauge size={25} /></div><div><span className="eyebrow">CURRENT RUN</span><h2>{hasPrediction ? 'Prediction loaded' : 'Waiting for forecast'}</h2><p>{hasPrediction ? `${date} · ${hour}:00 UTC · 2,450 pixels per field` : 'Ejecuta una inferencia para actualizar este panel.'}</p></div><span className={`statusPill ${hasPrediction ? 'good' : 'pending'}`}>{hasPrediction ? 'Verified output' : 'No output'}</span></div><div className="dashboardCards"><div><span>MODEL</span><b>{hasPrediction ? 'Equipo + Prime' : '—'}</b><small>15 + 21 networks</small></div><div><span>GRID</span><b>{hasPrediction ? '70 × 35' : '—'}</b><small>2,450 pixels</small></div><div><span>DEVICE</span><b>CUDA</b><small>GPU acceleration</small></div><div><span>VARIABLES</span><b>04</b><small>RH · T · U · V</small></div></div></section><section className="panel metricsDashboard"><div className="sectionHead"><div><span className="eyebrow">FORECAST METRICS</span><h2>Descriptive statistics</h2><p className="muted">Calculadas sobre los 2 450 píxeles de cada campo.</p></div><span className={`statusPill ${hasPrediction ? 'good' : 'pending'}`}>{hasPrediction ? 'Metrics updated' : 'Waiting for forecast'}</span></div><StatsTable result={result} /></section><section className="panel metricsPanel"><div className="sectionHead"><div><span className="eyebrow">QUALITY SIGNAL</span><h2>Validation context</h2></div><span className="metricTag">WRF TARGET REQUIRED</span></div><div className="metricsNote">RMSE y puntaje normalizado se calculan únicamente con un target WRF observado. El archivo test.npz solo contiene GFS, por lo que sus pronósticos no tienen una referencia real todavía.</div></section></>}
      {view === 'pipeline' && <><Header eyebrow="03 / PROCESSING" title="Model pipeline" description="Selecciona una etapa para inspeccionar su estado y dimensiones." /><section className="panel pipelinePanel"><div className="pipelineHeader"><div><span className="eyebrow">INFERENCE GRAPH</span><h2>From GFS to WRF</h2></div><span className={`statusPill ${ready ? 'good' : 'pending'}`}>{ready ? 'Artifacts ready' : 'Awaiting artifacts'}</span></div><div className="pipeline">{stages.map((s, i) => <div className="stageWrap" key={s.id}><button onClick={() => { setStage(s.id); navigate('maps') }} className={`stage ${s.tone} ${stage === s.id ? 'chosen' : ''}`}><span className="stageNum">{String(i + 1).padStart(2, '0')}</span><div><b>{s.title}</b><small>{s.subtitle}</small></div><code>{result ? '✓ ready' : s.size}</code></button>{i < stages.length - 1 && <div className="connector"><ArrowRight size={15} /></div>}</div>)}</div><div className="selectedStage"><div><span className="eyebrow">SELECTED STAGE</span><h3>{selected.title}</h3><p>{selected.subtitle}</p></div><span className={`statusPill ${result ? 'good' : 'pending'}`}>{result ? 'Prediction loaded' : 'No prediction loaded'}</span></div></section></>}
      {view === 'maps' && <><Header eyebrow="04 / SPATIAL EXPLORER" title="Weather maps" description="Inspecciona las variables y las etapas del pronóstico de alta resolución." /><section className="panel mapPanel"><div className="sectionHead"><div><span className="eyebrow">OUTPUT FIELD</span><h2>{variable} · {selected.title}</h2><p className="muted">{hasPrediction ? 'Mapa real generado por el modelo final.' : 'Los mapas aparecerán cuando exista una inferencia verificada.'}</p></div><span className="gridTag">70 × 35 GRID</span></div><div className="varTabs">{vars.map(v => <button key={v.id} onClick={() => setVariable(v.id)} className={variable === v.id ? 'active' : ''}>{v.id}<small>{v.name}</small></button>)}<button className="downloadButton" disabled={!result} onClick={downloadCsv}><Download size={14} /> Download CSV</button></div><div className="outputLayout"><div className="mapColumn">{result ? <div className="weatherMap"><div className="mapHeader"><b>{variable} · {selected.title}</b><span>{lo.toFixed(2)} — {hi.toFixed(2)} {vars.find(v => v.id === variable)?.unit}</span></div><svg viewBox="0 0 350 700" role="img" aria-label={`Mapa ${variable}`} className="heatmap">{field.map((row, y) => row.map((cell, x) => <rect key={`${y}-${x}`} x={x * 10} y={y * 10} width="10.2" height="10.2" fill={colour(cell)} />))}</svg></div> : <div className="emptyMap"><div className="mapIcon"><Map size={28} /></div><b>Waiting for model output</b><p>No hay matrices reales para {variable}. Ejecuta una inferencia para renderizar el campo espacial.</p><span>Variable: {variable} · {vars.find(v => v.id === variable)?.unit} · {selected.title}</span></div>}</div><div className="metricTable"><div className="tableTitle">Descriptive statistics <small>Resumen por campo espacial</small></div><StatsTable result={result} /></div></div></section></>}
      <footer><span><Activity size={13} /> PUCPandas</span><small>Scientific inference only · No synthetic forecast values</small></footer>
    </main>
  </div>
}

function StatsTable({ result }: { result: any }) {
  return <table><thead><tr><th>Variable</th><th>Unit</th><th>Mean</th><th>Min</th><th>Max</th><th>Std. dev.</th></tr></thead><tbody>{vars.map(v => { const s = result?.statistics?.[v.id]; return <tr key={v.id}><td><b>{v.id}</b> · {v.name}</td><td>{v.unit}</td><td>{s ? s.mean.toFixed(3) : '—'}</td><td>{s ? s.min.toFixed(3) : '—'}</td><td>{s ? s.max.toFixed(3) : '—'}</td><td>{s ? s.std.toFixed(3) : '—'}</td></tr> })}</tbody></table>
}

export default App;
