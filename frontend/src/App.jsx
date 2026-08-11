import React, { useState } from 'react';
import Sidebar from './components/Sidebar';
import Dashboard from './components/Dashboard';
import EvaluationLab from './components/EvaluationLab';
import BiasLab from './components/BiasLab';
import JudgeValidation from './components/JudgeValidation';
import History from './components/History';
import Settings from './components/Settings';

export default function App() {
  const [currentPage, setCurrentPage] = useState('dashboard');
  const [apiUrl, setApiUrl] = useState('http://localhost:8000');
  
  // Configurable token cost mapping (default configuration)
  const [tokenPricing, setTokenPricing] = useState({
    'gemini-3.5-flash': { input: 0.075, output: 0.30 },
    'gemini-3.6-flash': { input: 0.075, output: 0.30 },
    'gemini-1.5-flash': { input: 0.075, output: 0.30 },
    'gpt-4o': { input: 2.50, output: 10.00 },
    'mock-model': { input: 0.0, output: 0.0 }
  });

  const renderPage = () => {
    switch (currentPage) {
      case 'dashboard':
        return <Dashboard apiUrl={apiUrl} tokenPricing={tokenPricing} />;
      case 'eval-lab':
        return <EvaluationLab apiUrl={apiUrl} />;
      case 'bias-lab':
        return <BiasLab apiUrl={apiUrl} />;
      case 'validation':
        return <JudgeValidation apiUrl={apiUrl} />;
      case 'history':
        return <History apiUrl={apiUrl} />;
      case 'settings':
        return (
          <Settings 
            apiUrl={apiUrl} 
            setApiUrl={setApiUrl} 
            tokenPricing={tokenPricing} 
            setTokenPricing={setTokenPricing} 
          />
        );
      default:
        return <Dashboard apiUrl={apiUrl} tokenPricing={tokenPricing} />;
    }
  };

  return (
    <div className="app-container">
      <Sidebar currentPage={currentPage} setCurrentPage={setCurrentPage} />
      <main className="main-content">
        {renderPage()}
      </main>
    </div>
  );
}
