import React from 'react';
import { 
  LayoutDashboard, 
  FlaskConical, 
  Scale, 
  ShieldCheck, 
  History, 
  Settings as SettingsIcon,
  Cpu
} from 'lucide-react';

export default function Sidebar({ currentPage, setCurrentPage }) {
  const menuItems = [
    { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
    { id: 'eval-lab', label: 'Evaluation Lab', icon: FlaskConical },
    { id: 'bias-lab', label: 'Bias Lab', icon: Scale },
    { id: 'validation', label: 'Judge Validation', icon: ShieldCheck },
    { id: 'history', label: 'History Log', icon: History },
    { id: 'settings', label: 'Settings', icon: SettingsIcon },
  ];

  return (
    <aside className="sidebar">
      <div className="sidebar-logo">
        <Cpu size={28} className="text-accent-blue" style={{ strokeWidth: 2.5 }} />
        <span>JudgeBench</span>
      </div>
      <ul className="sidebar-menu">
        {menuItems.map((item) => {
          const Icon = item.icon;
          return (
            <li 
              key={item.id} 
              className={`sidebar-item ${currentPage === item.id ? 'active' : ''}`}
            >
              <a 
                href={`#${item.id}`} 
                onClick={(e) => {
                  e.preventDefault();
                  setCurrentPage(item.id);
                }}
              >
                <Icon size={18} />
                <span>{item.label}</span>
              </a>
            </li>
          );
        })}
      </ul>
    </aside>
  );
}
