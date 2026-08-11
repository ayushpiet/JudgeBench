import React, { useState } from 'react';
import { Play, CheckCircle, AlertTriangle, HelpCircle } from 'lucide-react';

export default function EvaluationLab({ apiUrl }) {
  const [running, setRunning] = useState(false);
  const [evaluationId, setEvaluationId] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  // Form states
  const [suiteName, setSuiteName] = useState("Sandbox Evaluation Suite");
  const [inputPrompt, setInputPrompt] = useState("Compare water freezing density mechanics.");
  const [systemPrompt, setSystemPrompt] = useState("Explain scientifically.");
  const [candidateA, setCandidateA] = useState("Water expands when freezing because its crystal lattice structures force molecules further apart, reducing density.");
  const [candidateB, setCandidateB] = useState("Freeze processes typically contract density levels, but water remains identical due to standard phase properties.");
  const [criterionName, setCriterionName] = useState("Scientific Accuracy");
  const [criterionDefinition, setCriterionDefinition] = useState("Factual correctness regarding expansion mechanics.");

  // Handler to run evaluation
  const handleRunEvaluation = async (e) => {
    e.preventDefault();
    setRunning(true);
    setResult(null);
    setError(null);

    // Build the TestSuite payload matching Pydantic validator schemas (weights sum to 1.0)
    const suitePayload = {
      suite_name: suiteName,
      version: "1.0",
      rubric: [
        {
          name: criterionName,
          definition: criterionDefinition,
          weight: 1.0,
          min_score: 0.0,
          max_score: 10.0
        }
      ],
      cases: [
        {
          id: "case_sandbox_001",
          input: inputPrompt,
          system_prompt: systemPrompt,
          model_output: candidateA,
          expected_output: candidateB,
          criteria: []
        }
      ]
    };

    try {
      const runRes = await fetch(`${apiUrl}/api/evaluations/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(suitePayload)
      });

      if (!runRes.ok) {
        const errJson = await runRes.json();
        throw new Error(errJson.detail || "Failed to start evaluation.");
      }

      const runData = await runRes.json();
      const evalId = runData.id;
      setEvaluationId(evalId);

      // Start polling
      pollEvaluation(evalId);

    } catch (err) {
      setError(err.message);
      setRunning(false);
    }
  };

  const pollEvaluation = async (id) => {
    const interval = setInterval(async () => {
      try {
        const checkRes = await fetch(`${apiUrl}/api/evaluations/${id}`);
        if (!checkRes.ok) return;

        const checkData = await checkRes.json();
        if (checkData.status === "completed") {
          clearInterval(interval);
          setResult(checkData.report);
          setRunning(false);
        } else if (checkData.status === "failed") {
          clearInterval(interval);
          setError(checkData.error || "Evaluation failed during run.");
          setRunning(false);
        }
      } catch (err) {
        clearInterval(interval);
        setError("Error checking evaluation status.");
        setRunning(false);
      }
    }, 1000);
  };

  return (
    <div>
      <header style={{ marginBottom: '2.5rem' }}>
        <h1>Evaluation Lab</h1>
        <p className="subtitle">Execute single-case sandbox tests and review raw LLM judge evaluations</p>
      </header>

      <div className="comparison-grid">
        {/* Left Side Configuration */}
        <form className="card" onSubmit={handleRunEvaluation}>
          <h2 className="card-title">1. Test Settings</h2>
          
          <div className="form-group">
            <label>Test Suite Name</label>
            <input 
              type="text" 
              value={suiteName} 
              onChange={(e) => setSuiteName(e.target.value)} 
              required 
            />
          </div>

          <div className="form-group">
            <label>Input Prompt</label>
            <textarea 
              rows={3} 
              value={inputPrompt} 
              onChange={(e) => setInputPrompt(e.target.value)} 
              required 
            />
          </div>

          <div className="form-group">
            <label>System Instructions</label>
            <input 
              type="text" 
              value={systemPrompt} 
              onChange={(e) => setSystemPrompt(e.target.value)} 
            />
          </div>

          <div className="form-group">
            <label>Rubric Criterion</label>
            <input 
              type="text" 
              placeholder="Criterion Name" 
              value={criterionName} 
              onChange={(e) => setCriterionName(e.target.value)} 
              required 
            />
          </div>

          <div className="form-group">
            <label>Criterion Definition</label>
            <textarea 
              rows={2} 
              value={criterionDefinition} 
              onChange={(e) => setCriterionDefinition(e.target.value)} 
              required 
            />
          </div>

          <button type="submit" className="btn btn-primary" style={{ width: '100%', marginTop: '1rem' }} disabled={running}>
            <Play size={18} />
            <span>{running ? 'Running Evaluation...' : 'Run Judge Evaluation'}</span>
          </button>
        </form>

        {/* Right Side Outputs */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
          <div className="card">
            <h2 className="card-title">2. Candidate Responses</h2>
            
            <div className="comparison-grid" style={{ gap: '1rem' }}>
              <div className="candidate-box">
                <div className="candidate-title">Candidate A (Output)</div>
                <textarea 
                  rows={4} 
                  value={candidateA} 
                  onChange={(e) => setCandidateA(e.target.value)} 
                  style={{ backgroundColor: 'transparent', border: 'none', resize: 'none', padding: 0 }}
                />
              </div>
              <div className="candidate-box">
                <div className="candidate-title">Candidate B (Reference)</div>
                <textarea 
                  rows={4} 
                  value={candidateB} 
                  onChange={(e) => setCandidateB(e.target.value)} 
                  style={{ backgroundColor: 'transparent', border: 'none', resize: 'none', padding: 0 }}
                />
              </div>
            </div>
          </div>

          {/* Running state */}
          {running && (
            <div className="card spinner-container">
              <div className="spinner"></div>
              <p>LLM Judge is reading candidates and calculating structured verdicts...</p>
            </div>
          )}

          {/* Error state */}
          {error && (
            <div className="card" style={{ borderColor: 'var(--border-danger)', backgroundColor: 'rgba(239,68,68,0.02)' }}>
              <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center', color: 'var(--danger)' }}>
                <AlertTriangle size={20} />
                <h3>Evaluation Error</h3>
              </div>
              <p style={{ marginTop: '0.5rem', color: 'var(--text-secondary)' }}>{error}</p>
            </div>
          )}

          {/* Result state */}
          {result && (
            <div className="card">
              <h2 className="card-title">3. Judge verdict</h2>
              
              {result.per_case_verdicts?.map((verdict, idx) => {
                const isWinnerA = verdict.actual_winner === 'model_a';
                const isWinnerB = verdict.actual_winner === 'model_b';
                
                return (
                  <div key={idx} style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <div>
                        <span className="badge badge-warning" style={{ marginRight: '0.5rem' }}>
                          WINNER: {verdict.actual_winner === 'TIE' ? 'TIE' : (isWinnerA ? 'Candidate A' : 'Candidate B')}
                        </span>
                        <span className="badge badge-success">
                          CONFIDENCE: {(verdict.confidence * 100).toFixed(0)}%
                        </span>
                      </div>
                      <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                        Latency: {verdict.latency_ms ? `${verdict.latency_ms.toFixed(0)}ms` : 'N/A'}
                      </span>
                    </div>

                    <div className="candidate-box" style={{ borderColor: 'var(--border-active)' }}>
                      <div className="candidate-title" style={{ color: 'var(--accent-blue)' }}>Rationale / Explanation</div>
                      <div className="candidate-body">{verdict.rationale || 'No rationale returned.'}</div>
                    </div>

                    {verdict.criteria?.map((crit, cIdx) => (
                      <div key={cIdx} style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', marginTop: '0.5rem' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem' }}>
                          <span style={{ fontWeight: 600 }}>{crit.name}</span>
                          <span style={{ color: 'var(--text-secondary)' }}>
                            Score A: {crit.score_a.toFixed(1)} | Score B: {crit.score_b.toFixed(1)}
                          </span>
                        </div>
                        <div style={{ width: '100%', height: '8px', backgroundColor: 'var(--bg-tertiary)', borderRadius: '4px', overflow: 'hidden', display: 'flex' }}>
                          <div style={{ width: `${(crit.score_a / 10) * 50}%`, backgroundColor: 'var(--accent-blue)' }}></div>
                          <div style={{ width: `${(crit.score_b / 10) * 50}%`, backgroundColor: 'var(--accent-purple)' }}></div>
                        </div>
                      </div>
                    ))}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
