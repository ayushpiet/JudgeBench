import React, { useState } from 'react';
import { Save, RefreshCw, Server, Coins, Database } from 'lucide-react';

export default function Settings({ apiUrl, setApiUrl, tokenPricing, setTokenPricing }) {
  const [localApiUrl, setLocalApiUrl] = useState(apiUrl);
  
  // Local states for gemini pricing
  const [geminiIn, setGeminiIn] = useState(tokenPricing['gemini-3.5-flash'].input);
  const [geminiOut, setGeminiOut] = useState(tokenPricing['gemini-3.5-flash'].output);
  
  // Local states for openai pricing
  const [openaiIn, setOpenaiIn] = useState(tokenPricing['gpt-4o'].input);
  const [openaiOut, setOpenaiOut] = useState(tokenPricing['gpt-4o'].output);

  const [saved, setSaved] = useState(false);

  const handleSave = (e) => {
    e.preventDefault();
    setApiUrl(localApiUrl);
    
    const updatedPricing = {
      ...tokenPricing,
      'gemini-3.5-flash': { input: Number(geminiIn), output: Number(geminiOut) },
      'gemini-3.6-flash': { input: Number(geminiIn), output: Number(geminiOut) },
      'gemini-1.5-flash': { input: Number(geminiIn), output: Number(geminiOut) },
      'gpt-4o': { input: Number(openaiIn), output: Number(openaiOut) }
    };
    
    setTokenPricing(updatedPricing);
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  return (
    <div style={{ maxWidth: '800px' }}>
      <header style={{ marginBottom: '2.5rem' }}>
        <h1>System Settings</h1>
        <p className="subtitle">Configure endpoint links, token pricing tiers, and diagnostic sandboxes</p>
      </header>

      <form className="card" onSubmit={handleSave} style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
        
        {/* Endpoint Configurations */}
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1.25rem', color: 'var(--accent-blue)' }}>
            <Server size={20} />
            <h2>API Connection Settings</h2>
          </div>
          <div className="form-group">
            <label>Backend API URL Endpoint</label>
            <input 
              type="url" 
              value={localApiUrl} 
              onChange={(e) => setLocalApiUrl(e.target.value)} 
              placeholder="http://localhost:8000"
              required 
            />
            <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
              Must match the active FastAPI uvicorn listener address.
            </span>
          </div>
        </div>

        <hr style={{ border: 'none', height: '1px', backgroundColor: 'var(--border-color)' }} />

        {/* Pricing configurations */}
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1.25rem', color: 'var(--accent-purple)' }}>
            <Coins size={20} />
            <h2>Token Cost Models (USD per 1 Million Tokens)</h2>
          </div>

          <div className="comparison-grid" style={{ gap: '1.5rem' }}>
            <div className="candidate-box" style={{ borderColor: 'var(--border-color)', margin: 0 }}>
              <div className="candidate-title">Google Gemini models</div>
              <div className="form-group" style={{ marginTop: '0.75rem' }}>
                <label>Input Rate</label>
                <input 
                  type="number" 
                  step="0.0001" 
                  value={geminiIn} 
                  onChange={(e) => setGeminiIn(e.target.value)} 
                  required 
                />
              </div>
              <div className="form-group">
                <label>Output Rate</label>
                <input 
                  type="number" 
                  step="0.0001" 
                  value={geminiOut} 
                  onChange={(e) => setGeminiOut(e.target.value)} 
                  required 
                />
              </div>
            </div>

            <div className="candidate-box" style={{ borderColor: 'var(--border-color)', margin: 0 }}>
              <div className="candidate-title">OpenAI GPT-4o models</div>
              <div className="form-group" style={{ marginTop: '0.75rem' }}>
                <label>Input Rate</label>
                <input 
                  type="number" 
                  step="0.0001" 
                  value={openaiIn} 
                  onChange={(e) => setOpenaiIn(e.target.value)} 
                  required 
                />
              </div>
              <div className="form-group">
                <label>Output Rate</label>
                <input 
                  type="number" 
                  step="0.0001" 
                  value={openaiOut} 
                  onChange={(e) => setOpenaiOut(e.target.value)} 
                  required 
                />
              </div>
            </div>
          </div>
        </div>

        <hr style={{ border: 'none', height: '1px', backgroundColor: 'var(--border-color)' }} />

        {/* Action button */}
        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '1rem', alignItems: 'center' }}>
          {saved && (
            <span style={{ color: 'var(--success)', fontWeight: 600, fontSize: '0.95rem' }}>
              ✓ Settings saved successfully!
            </span>
          )}
          <button type="submit" className="btn btn-primary" style={{ width: 'auto' }}>
            <Save size={16} />
            <span>Save Configuration</span>
          </button>
        </div>

      </form>
    </div>
  );
}
