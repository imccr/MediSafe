const sections = [
  {
    id: 'how-it-works',
    title: 'How it works',
    body: 'Choose medicines from the catalogue. MediSafe evaluates each unique pair and displays the model-predicted interaction label and score. The score is a model output, not a measure of clinical risk.',
  },
  {
    id: 'data-coverage',
    title: 'Data & coverage',
    body: 'In the current project snapshot, the graph contains 1,744 DrugBank medicines. The project maps 320 of 324 NLEM 2021 names to DrugBank records; 297 are present in this graph and 23 cannot currently be checked. The interaction model predicts one of 86 labels.',
  },
  {
    id: 'use-limits',
    title: 'Use and limitations',
    body: 'Predictions can be incomplete or incorrect. A pair not surfaced by the model is not confirmed safe. Severity may appear as Unknown when its separate model is unavailable; Unknown does not mean minor or safe. This tool does not diagnose, prescribe, or replace a qualified clinician or pharmacist.',
  },
]

export default function InfoPage() {
  return (
    <section className="info-page" aria-labelledby="info-title">
      <div className="info-heading">
        <p className="eyebrow">ABOUT MEDISAFE</p>
        <h1 id="info-title">About MediSafe Nepal</h1>
        <p>A medicine-pair review tool for doctors and pharmacists, focused on clear model output and its limitations.</p>
      </div>
      <div className="info-sections">
        {sections.map((section, index) => (
          <article className="info-section" id={section.id} key={section.id}>
            <span className="info-number" aria-hidden="true">{String(index + 1).padStart(2, '0')}</span>
            <h2>{section.title}</h2>
            <p>{section.body}</p>
          </article>
        ))}
      </div>
    </section>
  )
}
