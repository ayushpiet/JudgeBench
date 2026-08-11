import React, { useState, useEffect } from 'react';
import { Search, Eye, X, Calendar, Cpu, Layers } from 'lucide-react';

export default function History({ apiUrl }) {
  const [evaluations, setEvaluations] = useState([]);
  const [loading, setLoading] = useState(true);
  const [searchTerm, setSearchTerm] = useState("");
  const [selectedEval, setSelectedEval] = useState(null);

  useEffect(() => {
    async function loadHistory() {
      try {
        setLoading(true);
        const res = await fetch(`${apiUrl}/api/evaluations`);
        if (res.ok) {
          const data = await res.json();
          // Filter to completed evaluations
          setEvaluations(data.filter(e => e.status === 'completed'));
        }
      } catch (err) {
        console.error("Failed to load history list:", err);
      } finally {
        setLoading(false);
      }
    }
    loadHistory();
  }, [apiUrl]);

  const filtered = evaluations.filter(e => 
    e.suite_name?.toLowerCase().includes(searchTerm.toLowerCase()) ||
    e.id?.includes(searchTerm)
  );

  return (
    <div style={{ display: 'flex', gap: '2rem', position: 'relative' }}>
      <div style={{ flex: 1 }}>
        <header style={{ marginBottom: '2.5rem' }}>
          <h1>Evaluation History</h1>
          <p className="subtitle">Audit logs and raw execution records of LLM judge evaluations</p>
        </header>

        {/* Search Bar */}
        <div className="card" style={{ padding: '1rem 1.5rem', marginBottom: '2rem', display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
          <Search size={18} style={{ opacity: 0.4 }} />
          <input 
            type="text" 
            placeholder="Search by evaluation ID or suite name..." 
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            style={{ border: 'none', background: 'transparent', padding: 0 }}
          />
        </div>

        {loading ? (
          <div className="spinner-container">
            <div className="spinner"></div>
            <p>Loading historical records...</p>
          </div>
        ) : filtered.length === 0 ? (
          <div className="card" style={{ textAlign: 'center', padding: '4rem 2rem' }}>
            <Layers size={40} style={{ opacity: 0.15, marginBottom: '1rem' }} />
            <h3>No Records Found</h3>
            <p className="subtitle" style={{ margin: 0 }}>No matches found for your search term or no evaluations completed.</p>
          </div>
        ) : (
          <div className="card" style={{ padding: 0, overflowX: 'auto' }}>
            <table className="audit-table">
              <thead>
                <tr>
                  <th>Suite Name</th>
                  <th>Evaluation ID</th>
                  <th>Judge Model</th>
                  <th>Date Created</th>
                  <th>Verdict</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((item) => {
                  const date = item.created_at ? new Date(item.created_at).toLocaleString() : 'N/A';
                  const metrics = item.report?.aggregate_metrics || {};
                  
                  return (
                    <tr key={item.id} onClick={() => setSelectedEval(item)}>
                      <td><span style={{ fontWeight: 600 }}>{item.suite_name}</span></td>
                      <td><code style={{ fontSize: '0.8rem', opacity: 0.6 }}>{item.id.slice(0, 8)}...</code></td>
                      <td><code>{item.report?.configuration?.judge_model || 'gpt-4o'}</code></td>
                      <td>{date}</td>
                      <td>
                        <span className="badge badge-success" style={{ marginRight: '0.25rem' }}>
                          A: {metrics.model_a_wins || 0}
                        </span>
                        <span className="badge badge-danger">
                          B: {metrics.model_b_wins || 0}
                        </span>
                      </td>
                      <td>
                        <button className="btn btn-secondary" style={{ padding: '0.4rem 0.8rem', fontSize: '0.8rem' }}>
                          <Eye size={12} />
                          <span>Audit</span>
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Details Slide-Over / Sidebar panel */}
      {selectedEval && (
        <div className="card" style={{ 
          width: '450px', 
          height: 'calc(100vh - 5rem)', 
          position: 'sticky', 
          top: '2.5rem',
          borderLeft: '1px solid var(--border-color)',
          overflowY: 'auto',
          margin: 0
        }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '2rem' }}>
            <h2>Audit Details</h2>
            <button className="btn btn-secondary" style={{ padding: '0.4rem' }} onClick={() => setSelectedEval(null)}>
              <X size={16} />
            </button>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
            <div className="form-group">
              <label>Evaluation ID</label>
              <input type="text" value={selectedEval.id} readOnly />
            </div>

            <div className="form-group">
              <label>Suite Name</label>
              <input type="text" value={selectedEval.suite_name} readOnly />
            </div>

            <div className="form-group">
              <label>Created Timestamp</label>
              <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
                <Calendar size={14} />
                <span>{new Date(selectedEval.created_at).toLocaleString()}</span>
              </div>
            </div>

            {/* Verdict details */}
            <div className="form-group">
              <label>Aggregated Verdicts</label>
              <div style={{ display: 'flex', gap: '0.5rem', marginTop: '0.25rem' }}>
                <div style={{ flex: 1, backgroundColor: 'var(--bg-tertiary)', padding: '0.75rem', borderRadius: '6px', textAlign: 'center' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Model A Wins</div>
                  <div style={{ fontSize: '1.25rem', fontWeight: 700 }}>{selectedEval.report?.aggregate_metrics?.model_a_wins || 0}</div>
                </div>
                <div style={{ flex: 1, backgroundColor: 'var(--bg-tertiary)', padding: '0.75rem', borderRadius: '6px', textAlign: 'center' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Model B Wins</div>
                  <div style={{ fontSize: '1.25rem', fontWeight: 700 }}>{selectedEval.report?.aggregate_metrics?.model_b_wins || 0}</div>
                </div>
                <div style={{ flex: 1, backgroundColor: 'var(--bg-tertiary)', padding: '0.75rem', borderRadius: '6px', textAlign: 'center' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Ties</div>
                  <div style={{ fontSize: '1.25rem', fontWeight: 700 }}>{selectedEval.report?.aggregate_metrics?.ties || 0}</div>
                </div>
              </div>
            </div>

            {/* Token details */}
            <div className="form-group">
              <label>Token consumption</label>
              <div style={{ display: 'flex', gap: '0.5rem', marginTop: '0.25rem' }}>
                <div style={{ flex: 1, backgroundColor: 'var(--bg-tertiary)', padding: '0.75rem', borderRadius: '6px', textAlign: 'center' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Input Tokens</div>
                  <div style={{ fontSize: '1.1rem', fontWeight: 600 }}>{selectedEval.report?.token_usage?.input_tokens || 0}</div>
                </div>
                <div style={{ flex: 1, backgroundColor: 'var(--bg-tertiary)', padding: '0.75rem', borderRadius: '6px', textAlign: 'center' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Output Tokens</div>
                  <div style={{ fontSize: '1.1rem', fontWeight: 600 }}>{selectedEval.report?.token_usage?.output_tokens || 0}</div>
                </div>
              </div>
            </div>

            {/* Raw JSON viewer */}
            <div className="form-group">
              <label>Raw evaluation report JSON</label>
              <textarea 
                rows={10} 
                value={JSON.stringify(selectedEval.report, null, 2)} 
                readOnly 
                style={{ fontFamily: 'monospace', fontSize: '0.8rem', backgroundColor: 'var(--bg-tertiary)' }}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
