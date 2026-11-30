import { Card, PageHeader } from '../components/ui'

const REFS = [
  ['Thulasi et al.', 'Machine Learning Framework for Crop Yield Prediction under Climate Variability', 'IEEE ETAACT 2026, doi:10.1109/ETAACT69135.2026.11541517', 'Base paper: stage-wise climate-stress features + SPEI + tree models + SHAP.'],
  ['Augustin, Gopinath, Karali, Rao', 'Machine-learning crop-yield modelling with climate, soil and remote-sensing features', 'IEEE Access 13:70018–70043, 2025, doi:10.1109/ACCESS.2025.3562397', 'Model line-up, time-aware validation, SHAP, in-season early forecast.'],
  ['Liu et al.', 'County-level rice yield estimation with meteorology, remote sensing and soil', 'IEEE JSTARS 19:13959–13972, 2026, doi:10.1109/JSTARS.2026.3680496', 'Growth-stage windows and zoning; leave-one-year-out validation.'],
  ['Zou, Mao, Meng, Bateni, Shi', 'Phase-Informed Cross-Variable Transformer for County-Level Corn Yield Estimation', 'IEEE GRSL 23:2508605, 2026, doi:10.1109/LGRS.2026.3743156', 'Forward-chaining validation within season.'],
  ['Gu et al.', 'SPEI drought and crop loss', 'IEEE JSTARS 2025, doi:10.1109/JSTARS.2025.3572312', 'Link between SPEI drought and crop loss.'],
  ['Vicente-Serrano, Beguería, López-Moreno', 'A multiscalar drought index sensitive to global warming: the SPEI', 'Journal of Climate 23(7), 2010', 'Definition of SPEI.'],
  ['Breiman', 'Random Forests', 'Machine Learning 45:5–32, 2001', 'The champion algorithm.'],
  ['Lundberg & Lee', 'A Unified Approach to Interpreting Model Predictions', 'NeurIPS 2017', 'SHAP.'],
]
export const TEAM: [string, string][] = [['Harshini Bhandary', '202401040151'], ['Parth Shingane', '202401040210'], ['Dhruv Bompilwar', '202401040200']]
export default function About() {
  return (
    <div className="space-y-6">
      <PageHeader title="About" lead="Project details, references and how to cite the data." />
      <Card title="Team"><div className="grid gap-3 sm:grid-cols-3">{TEAM.map(([n, prn]) => <div key={prn} className="rounded-xl border border-rule p-3"><div className="font-semibold">{n}</div><div className="text-[13px] text-muted">PRN {prn}</div></div>)}</div></Card>
      <Card title="Submission details"><dl className="grid gap-x-8 gap-y-2 text-[14.5px] sm:grid-cols-2">
        {[['Course', 'Artificial Intelligence & Machine Learning (2304322L)'], ['Institute', 'MIT Academy of Engineering, Computer Engineering, TY B.Tech Sem V'], ['GitHub', '{{GITHUB_URL}}'], ['Live app', '{{APP_URL}}'], ['Problem statement', 'District-level early warning of kharif rice crop failure in India']].map(([k, v]) => <div key={k} className="flex justify-between gap-4 border-b border-rule py-1.5"><dt className="text-muted">{k}</dt><dd className="text-right font-semibold">{v}</dd></div>)}</dl></Card>
      <Card title="References" sub="Papers were checked against Crossref before being listed"><ol className="list-decimal space-y-3 pl-5 text-[14px]">{REFS.map(r => <li key={r[1]}><b>{r[0]}.</b> {r[1]}. <span className="text-muted">{r[2]}.</span> <span className="italic">{r[3]}</span></li>)}</ol></Card>
      <Card title="Data attribution"><ul className="list-disc space-y-1 pl-5 text-[14px]"><li>ICRISAT District Level Database (Mendeley, doi:10.17632/ywp3y5j9vv.1), CC BY 4.0.</li><li>DES Crop-wise Area, Production and Yield (via India Data Portal), Government of India open data.</li><li>India Meteorological Department, Pune — gridded rainfall (0.25°) and temperature, plus real-time data, under IMD terms of use.</li><li>geoBoundaries IND ADM1/ADM2 (2021), ODbL 1.0.</li></ul></Card>
    </div>
  )
}
