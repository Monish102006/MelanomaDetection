import { useNavigate, useLocation } from 'react-router-dom';
import { useAuth } from './AuthContext';

const PRIVILEGED_ROLES = new Set(['researcher', 'practitioner', 'admin']);

const navSections = [
  {
    title: null,
    items: [
      { path: '/home', label: 'Overview', altPaths: ['/', '/dashboard'] },
    ],
  },
  {
    title: 'Records',
    items: [
      { path: '/results', label: 'Latest analysis', altPaths: [] },
      { path: '/history', label: 'Analysis history', altPaths: ['/reports'] },
    ],
  },
  {
    title: 'Account',
    items: [
      { path: '/profile', label: 'Profile', altPaths: [] },
      { path: '/settings', label: 'Settings', altPaths: [] },
      { path: '/help', label: 'Help and guidance', altPaths: [] },
    ],
  },
];

export default function Sidebar({
  mobileOpen = false,
  onCloseMobile,
  collapsed = false,
  onRequestSignOut,
}) {
  const { user } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();

  const initials =
    ((user?.first_name?.[0] || '') + (user?.last_name?.[0] || '')).toUpperCase() || 'MD';

  const displayName = user ? `${user.first_name} ${user.last_name}` : 'User';

  const handleNavClick = (path) => {
    navigate(path);
    if (onCloseMobile) onCloseMobile();
  };

  const isPrivileged = PRIVILEGED_ROLES.has(user?.role);

  // Inject clinical tools section for privileged roles
  const visibleSections = isPrivileged
    ? [
        navSections[0],
        {
          title: 'Clinical work',
          items: [
            { path: '/upload', label: 'New lesion analysis', altPaths: ['/new-check'] },
            { path: '/patients', label: 'Patient records', altPaths: [] },
            { path: '/history', label: 'Recent analyses', altPaths: ['/reports'] },
          ],
        },
        navSections[2],
      ]
    : navSections;

  const isItemActive = (item) => {
    const current = location.pathname;
    if (current === item.path) return true;
    if (item.path === '/results' && current.startsWith('/results')) return true;
    return item.altPaths && item.altPaths.includes(current);
  };

  return (
    <>
      {mobileOpen && (
        <div
          className="modal-backdrop sidebar-backdrop"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}
      <aside
        className={`sidebar ${mobileOpen ? 'mobile-open' : ''} ${collapsed ? 'sidebar-collapsed' : ''}`}
        id="sidebar"
        aria-label="Application Sidebar"
      >
        <div className="sidebar-brand" onClick={() => handleNavClick('/home')} style={{ cursor: 'pointer' }}>
          {!collapsed && (
            <div className="sidebar-brand-text">
              MelaDetect<span> AI</span>
            </div>
          )}
          {collapsed && <div className="sidebar-brand-monogram" aria-label="MelaDetect AI">M</div>}
        </div>

        <nav className="sidebar-nav" aria-label="Main Navigation">
          {visibleSections.map((section, sectionIndex) => (
            <div key={section.title || sectionIndex} className="nav-section-group">
              {!collapsed && section.title && <div className="nav-section-title">{section.title}</div>}
              {section.items.map((item) => {
                const active = isItemActive(item);
                return (
                  <button
                    key={item.path}
                    type="button"
                    className={`nav-item ${active ? 'active' : ''}`}
                    onClick={() => handleNavClick(item.path)}
                    aria-current={active ? 'page' : undefined}
                    title={collapsed ? item.label : undefined}
                  >
                    {collapsed ? (
                      <span className="nav-label-collapsed" aria-hidden="true">{item.label.charAt(0)}</span>
                    ) : (
                      <span className="nav-label">{item.label}</span>
                    )}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          {user && (
            <div
              className="sidebar-user-info"
              onClick={() => handleNavClick('/profile')}
              role="button"
              tabIndex={0}
              title={collapsed ? displayName : undefined}
            >
              <div className="sidebar-user-avatar" aria-hidden="true">
                {initials}
              </div>
              {!collapsed && (
                <div className="sidebar-user-details">
                  <span className="sidebar-user-name">{displayName}</span>
                </div>
              )}
            </div>
          )}
          <button
            type="button"
            className="nav-item sidebar-signout-btn"
            onClick={onRequestSignOut}
            aria-label="Sign out of your account"
            title={collapsed ? 'Sign Out' : undefined}
          >
            {collapsed ? <span className="nav-label-collapsed" aria-hidden="true">S</span> : <span className="nav-label">Sign out</span>}
          </button>
        </div>
      </aside>
    </>
  );
}
