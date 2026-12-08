import { useEffect, useMemo, useState } from 'react';
import { Activity, ArrowDown, ArrowRight, CloudUpload, Database, Download, FileCheck2, FileWarning, Layers3, Map, RefreshCw, Server, Workflow } from 'lucide-react';

const API = import.meta.env.VITE_API_URL;
type Artifact = { path: string; label: string; exists: boolean };
type Stage = { id: string; title: string; subtitle: string; size: string; tone: string };
const stages: Stage[] = [
  { id: 'gfs', title: 'GFS input', subtitle: 'Pronóstico global original', size: '17 × 13', tone: 'slate' },
  { id: 'interp', title: 'Interpolación bilineal', subtitle: 'Rejilla de alta resolución', size: '70 × 35', tone: 'blue' },
  { id: 'bias', title: 'Borrador corregido', subtitle: 'GFS interpolado + sesgo', size: '70 × 35', tone: 'teal' },
  { id: 'team', title: 'Modelo del equipo', subtitle: '5 recetas × 3 semillas', size: '70 × 35', tone: 'green' },
  { id: 'prime', title: 'PucpPandaPrime', subtitle: '7 variantes × 3 semillas + 2 Ridge', size: '70 × 35', tone: 'violet' },
  { id: 'final', title: 'Mezcla final', subtitle: '0.6 × Equipo + 0.4 × Prime', size: '70 × 35', tone: 'dark' },
  { id: 'delta', title: 'Corrección δ', subtitle: 'Exclusiva del test julio–agosto', size: '70 × 35', tone: 'amber' },
];
const vars = [{ id: 'RH', name: 'Humedad relativa', unit: '%', color: 'blue' }, { id: 'T', name: 'Temperatura', unit: 'K', color: 'heat' }, { id: 'U', name: 'Viento zonal', unit: 'm/s', color: 'wind' }, { id: 'V', name: 'Viento meridional', unit: 'm/s', color: 'wind' }];
function App() {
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
  async function refresh() {
    try {
      const [a, h, d] = await Promise.all([fetch(`${API}/api/artifacts`), fetch(`${API}/api/health`), fetch(`${API}/api/historical`)]);
      const aj = await a.json(), hj = await h.json(), dj = await d.json();
      setArtifacts(aj.artifacts || []); setHealth(hj); setHistory(dj.files || []);
    } catch { setMessage('No se pudo conectar con el backend. Inicia FastAPI en el puerto 8000.'); }
  }
  useEffect(() => { refresh() }, []);
  const ready = !!health?.inference_ready;
  const missing = artifacts.filter(a => !a.exists);
  async function submit() {
    if (!file) { setMessage('Selecciona un archivo GFS primero.'); return }
    setBusy(true); setMessage(''); setResult(null); setStage('gfs');
    try {
      const fd = new FormData(); fd.append('file', file);
      const r = await fetch(`${API}/api/predict/upload`, { method: 'POST', body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || 'La inferencia falló.');
      setResult(j); setStage('final'); setMessage(j.message || 'Inferencia completada con resultados reales.');
      await refresh();
    } catch (e) { setMessage(e instanceof Error ? e.message : 'No se pudo enviar el archivo. Verifica que FastAPI esté activo.') }
    finally { setBusy(false) }
  }
  async function runHistorical() {
    setBusy(true); setMessage('Ejecutando inferencia histórica…'); setResult(null); setStage('gfs');
    try {
      const r = await fetch(`${API}/api/predict/historical?date=${encodeURIComponent(date)}&hour=${encodeURIComponent(hour)}`, { method: 'POST' });
      const j = await r.json(); if (!r.ok) throw new Error(j.detail || 'La inferencia falló.');
      setResult(j); setStage('final'); setMessage(j.message || 'Inferencia histórica completada.');
    } catch (e) { setMessage(e instanceof Error ? e.message : 'No se pudo ejecutar la inferencia histórica.') }
    finally { setBusy(false) }
  }
  function downloadCsv() {
    const grid = result?.stages?.final?.[0];
    if (!grid) return;
    const stamp = `${date.replace(/-/g, '')}${hour.padStart(2, '0')}`;
    const lines = ['id,RH,T,U,V'];
    grid.forEach((row: number[][], r: number) => row.forEach((cell: number[], c: number) => {
      lines.push(`${stamp}_${String(r).padStart(2, '0')}_${String(c).padStart(2, '0')},${cell.map(v => Number(v).toFixed(3)).join(',')}`);
    }));
    const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob); const a = document.createElement('a');
    a.href = url; a.download = `pucpandas_${stamp}.csv`; a.click(); URL.revokeObjectURL(url);
  }
  const selected = stages.find(s => s.id === stage)!;
  const stageKey: Record<string, string> = { gfs: 'gfs_interpolated', interp: 'gfs_interpolated', bias: 'ridge_general', team: 'team', prime: 'prime', final: 'final', delta: 'final' };
  const field: number[][] = result?.stages?.[stageKey[stage]]?.[0]?.map((row: any[]) => row.map((cell: any[]) => cell[vars.findIndex(v => v.id === variable)])) || [];
  const flatField = field?.flat() || [];
  const lo = flatField.length ? Math.min(...flatField) : 0, hi = flatField.length ? Math.max(...flatField) : 1;
  const colour = (value: number) => { const t = (value - lo) / ((hi - lo) || 1); return `hsl(${220 - 220 * t}, 85%, ${35 + 30 * t}%)`; };
  return <div className="app">
    <aside className="sidebar">
      <div className="brand"><div className="brandIcon"><Activity size={21} /></div><div><b>PUCPandas</b><small>WEATHER DOWNSCALING</small></div></div>
      <div className="navLabel">WORKSPACE</div>
      <a className="nav active"><Layers3 size={17} /> Prediction studio</a>
      <a className="nav"><Workflow size={17} /> Model pipeline</a>
      <a className="nav"><Map size={17} /> Spatial explorer</a>
      <div className="sideBottom"><div className="serverDot" /><div><b>Inference engine</b><small>{ready ? 'Artifacts ready' : 'Setup required'}</small></div></div>
    </aside>
    <main>
      <header><div><span className="eyebrow">CORDILLERA BLANCA · PERÚ</span><h1>Prediction studio</h1><p>Transformación meteorológica de 27 km a 3 km mediante ensambles de aprendizaje profundo.</p></div><button className="iconButton" onClick={refresh}><RefreshCw size={17} /></button></header>
      <section className="stats">
        <div className="stat"><span>INPUT RESOLUTION</span><b>27 km</b><small>GFS · 17 × 13</small></div>
        <div className="stat"><span>OUTPUT RESOLUTION</span><b>3 km</b><small>WRF grid · 70 × 35</small></div>
        <div className="stat"><span>OUTPUT VARIABLES</span><b>04</b><small>RH · T · U · V</small></div>
        <div className="stat"><span>MODEL ARTIFACTS</span><b>{health ? `${health.artifacts_found}/${health.artifacts_total}` : '—'}</b><small>{ready ? 'Ready' : 'Missing files'}</small></div>
      </section>
      <section className="panel inputPanel">
        <div className="sectionHead"><div><span className="eyebrow">01 / INPUT</span><h2>Configure forecast</h2></div><div className="modeSwitch"><button className={mode === 'historical' ? 'selected' : ''} onClick={() => setMode('historical')}><Database size={15} /> Historical demo</button><button className={mode === 'upload' ? 'selected' : ''} onClick={() => setMode('upload')}><CloudUpload size={15} /> GFS upload</button></div></div>
        {mode === 'historical' ? <div className="inputGrid"><label>Forecast date<input type="date" value={date} onChange={e => setDate(e.target.value)} /></label><label>UTC hour<select value={hour} onChange={e => setHour(e.target.value)}>{Array.from({ length: 24 }, (_, i) => <option value={String(i).padStart(2, '0')}>{String(i).padStart(2, '0')}:00 UTC</option>)}</select></label><div className="historyInfo"><Database size={18} /><div><b>{history.length} historical files found</b><small>{history.length ? 'Dataset listo para inferencia real.' : 'Place the GFS historical inputs in data/historical/.'}</small></div><button className="primary" disabled={!history.length || busy} onClick={runHistorical}>{busy ? 'Infiriendo…' : 'Run inference'} <ArrowRight size={15} /></button></div></div>
          : <div className="uploadBox"><input type="file" accept=".npz,.npy,.nc,.grib,.grb,.grb2" onChange={e => setFile(e.target.files?.[0] || null)} /><CloudUpload size={25} /><b>{file ? file.name : 'Choose GFS input file'}</b><small>Accepted: NPZ, NPY, NetCDF or GRIB</small><button className="primary" disabled={!file || busy} onClick={submit}>{busy ? 'Checking…' : 'Validate input & run'} <ArrowRight size={15} /></button></div>}
        {message && <div className="notice"><FileWarning size={17} />{message}</div>}
        {!ready && <div className="warning"><FileWarning size={18} /><div><b>Inference is not ready</b><p>Faltan artefactos externos. La aplicación no generará valores ficticios. Consulta la lista de archivos y sus rutas.</p><button className="textButton" onClick={() => setShowArtifacts(!showArtifacts)}>{showArtifacts ? 'Hide artifact checklist' : 'View artifact checklist'} <ArrowRight size={14} /></button></div></div>}
        {showArtifacts && (
          <div className="artifactList">
            {artifacts.map((a, index) => (
              <div className="artifactRow" key={a.path ?? index}>
                <span>
                  {a.exists ? (
                    <FileCheck2 size={15} className="ok" />
                  ) : (
                    <FileWarning size={15} className="bad" />
                  )}
                  {a.path}
                </span>
                <small>{a.exists ? "Found" : "Missing"}</small>
              </div>
            ))}
          </div>
        )}
      </section>
      <section className="panel">
        <div className="sectionHead"><div><span className="eyebrow">02 / PROCESSING</span><h2>Model pipeline</h2><p className="muted">Selecciona una etapa para inspeccionar su estado y sus dimensiones.</p></div><span className={`statusPill ${ready ? 'good' : 'pending'}`}>{ready ? 'Artifacts ready' : 'Awaiting artifacts'}</span></div>
        <div className="pipeline">{stages.map((s, i) => <div className="stageWrap" key={s.id}><button onClick={() => setStage(s.id)} className={`stage ${s.tone} ${stage === s.id ? 'chosen' : ''}`}><span className="stageNum">{String(i + 1).padStart(2, '0')}</span><div><b>{s.title}</b><small>{s.subtitle}</small></div><code>{result ? '✓ ready' : s.size}</code></button>{i < stages.length - 1 && <div className="connector"><ArrowDown size={15} /></div>}</div>)}</div>
        <div className="selectedStage"><div><span className="eyebrow">SELECTED STAGE</span><h3>{selected.title}</h3><p>{selected.subtitle}</p></div><span className={`statusPill ${result ? 'good' : 'pending'}`}>{result ? 'Prediction loaded' : 'No prediction loaded'}</span></div>
      </section>
      <section className="panel">
        <div className="sectionHead"><div><span className="eyebrow">03 / SPATIAL OUTPUT</span><h2>Weather maps</h2><p className="muted">Los mapas aparecerán cuando exista una inferencia verificada.</p></div><span className="gridTag">70 × 35 GRID</span></div>
        <div className="varTabs">{vars.map(v => <button onClick={() => setVariable(v.id)} className={variable === v.id ? 'active' : ''}>{v.id}<small>{v.name}</small></button>)}<button className="downloadButton" disabled={!result} onClick={downloadCsv}><Download size={14} /> Download CSV</button></div>
        <div className="outputLayout"><div className="mapColumn">{result ? <div className="weatherMap"><div className="mapHeader"><b>{variable} · {selected.title}</b><span>{lo.toFixed(2)} — {hi.toFixed(2)} {vars.find(v => v.id === variable)?.unit}</span></div><svg viewBox="0 0 350 700" role="img" aria-label={`Mapa ${variable}`} className="heatmap">{field.map((row, y) => row.map((cell, x) => <rect key={`${y}-${x}`} x={x * 10} y={y * 10} width="10.2" height="10.2" fill={colour(cell)} />))}</svg></div> : <div className="emptyMap"><div className="mapIcon"><Map size={28} /></div><b>Waiting for model output</b><p>No hay matrices reales para {variable}. Ejecuta una inferencia para renderizar el campo espacial.</p><span>Variable: {variable} · {vars.find(v => v.id === variable)?.unit} · {selected.title}</span></div>}</div><div className="metricTable"><div className="tableTitle">Descriptive statistics <small>{result ? 'Calculadas sobre los 2 450 píxeles de cada campo.' : 'Se calcularán sobre los 2 450 píxeles de cada campo.'}</small></div><table><thead><tr><th>Variable</th><th>Unit</th><th>Mean</th><th>Min</th><th>Max</th><th>Std. dev.</th></tr></thead><tbody>{vars.map(v => { const s = result?.statistics?.[v.id]; return <tr key={v.id}><td><b>{v.id}</b> · {v.name}</td><td>{v.unit}</td><td>{s ? s.mean.toFixed(3) : '—'}</td><td>{s ? s.min.toFixed(3) : '—'}</td><td>{s ? s.max.toFixed(3) : '—'}</td><td>{s ? s.std.toFixed(3) : '—'}</td></tr> })}</tbody></table></div></div>
      </section>
      <footer>PUCPandas MVP · Scientific inference only · No synthetic forecast values</footer>
    </main>
  </div>
}
export default App;
