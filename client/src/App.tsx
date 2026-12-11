import { lazy, Suspense } from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';
import { useAuthStore } from './store/authStore';
import SplashScreen from './components/SplashScreen';
import PageTransition from './components/PageTransition';
import PatientLayout from './pages/patient/PatientLayout';
import Login from './pages/Login';
import Register from './pages/Register';
import Home from './pages/patient/Home';
import Chat, { LegacyCompanionRedirect } from './pages/patient/Chat';

// 登录、首页与倾诉优先就绪。通话和其他角色模块在进入对应页面时加载。
const WearableReplay = lazy(() => import('./pages/WearableReplay'));
const Healing = lazy(() => import('./pages/patient/Healing'));
const Experts = lazy(() => import('./pages/patient/Experts'));
const PatientRoom = lazy(() => import('./pages/patient/PatientRoom'));
const Settings = lazy(() => import('./pages/patient/Settings'));
const Companions = lazy(() => import('./pages/patient/Companions'));
const MyGrowth = lazy(() => import('./pages/patient/MyGrowth'));
const Profile = lazy(() => import('./pages/patient/Profile'));
const MyDigitalTwin = lazy(() => import('./pages/patient/MyDigitalTwin'));
const VoiceCall = lazy(() => import('./pages/patient/VoiceCall'));
const ConsultantLayout = lazy(() => import('./pages/consultant/ConsultantLayout'));
const ConsultantDashboard = lazy(() => import('./pages/consultant/ConsultantDashboard'));
const ConsultantAppointments = lazy(() => import('./pages/consultant/ConsultantAppointments'));
const ConsultantConsultations = lazy(() => import('./pages/consultant/ConsultantConsultations'));
const ConsultantCrisisTodo = lazy(() => import('./pages/consultant/ConsultantCrisisTodo'));
const ConsultantProfiles = lazy(() => import('./pages/consultant/ConsultantProfiles'));
const ConsultantRoom = lazy(() => import('./pages/consultant/ConsultantRoom'));
const ConsultantSettings = lazy(() => import('./pages/consultant/ConsultantSettings'));
const AdminLayout = lazy(() => import('./pages/admin/AdminLayout'));
const Dashboard = lazy(() => import('./pages/admin/Dashboard'));
const AdminUsers = lazy(() => import('./pages/admin/AdminUsers'));
const AdminConsultants = lazy(() => import('./pages/admin/AdminConsultants'));
const AdminReview = lazy(() => import('./pages/admin/AdminReview'));
const AdminCrisis = lazy(() => import('./pages/admin/AdminCrisis'));
const AdminFeedback = lazy(() => import('./pages/admin/AdminFeedback'));

function PrivateRoute({ children }: { children: React.ReactNode }) {
  const isAuthenticated = useAuthStore((state) => state.isAuthenticated);
  return isAuthenticated ? <>{children}</> : <Navigate to="/login" />;
}

function RoleRoute({ children, role }: { children: React.ReactNode; role: string }) {
  const userRole = useAuthStore((state) => state.user?.role);
  if (userRole === role) return <>{children}</>;
  // 角色不匹配，跳转到对应页面
  if (userRole === 'PATIENT') return <Navigate to="/" replace />;
  if (userRole === 'CONSULTANT') return <Navigate to="/consultant" replace />;
  if (userRole === 'ADMIN') return <Navigate to="/admin" replace />;
  return <Navigate to="/login" replace />;
}

export default function App() {
  /**
   * 路由过渡动画（见 components/PageTransition.tsx）分两层：
   *
   *  · 三个 Layout（患者 / 咨询师 / 管理）内部各自包内容区 —— 顶栏、侧边栏、
   *    底部 Tab 不参与动画，只有页面主体过渡。**不要**把整个 `<Routes>` 包一层：
   *    那会让 Layout 在每次切页时重挂，PatientLayout 里的 `AnxietyProvider`、
   *    通知轮询、通话相关的副作用会跟着重来一遍。
   *
   *  · 不进布局的整屏路由（登录 / 注册 / AI 通话）在这里包 —— 它们本来就整屏换，
   *    用 `variant="screen"`：通话页根节点是 position: fixed，只能用 opacity，不能 transform。
   */
  return (
    <>
      <SplashScreen />
      <Suspense fallback={<p role="status" style={{ padding: '24px', textAlign: 'center' }}>正在加载页面…</p>}>
      <Routes>
      <Route path="/login" element={<PageTransition variant="screen"><Login /></PageTransition>} />
      <Route path="/register" element={<PageTransition variant="screen"><Register /></PageTransition>} />
      <Route path="/wearable-replay" element={<WearableReplay />} />

      {/* AI 陪伴通话：整屏页面，**刻意**与 /login 同级、不进 PatientLayout ——
          带上侧边栏就不像"打电话"了。会话 id 可选：无 id 时页面自己建一个
          再 replace 到 /call/<id>（见 VoiceCall.tsx 的会话生命周期）。 */}
      <Route path="/call" element={<PrivateRoute><RoleRoute role="PATIENT"><PageTransition variant="screen"><VoiceCall /></PageTransition></RoleRoute></PrivateRoute>} />
      <Route path="/call/:conversationId" element={<PrivateRoute><RoleRoute role="PATIENT"><PageTransition variant="screen"><VoiceCall /></PageTransition></RoleRoute></PrivateRoute>} />

      {/* 患者端 */}
      <Route path="/" element={<PrivateRoute><RoleRoute role="PATIENT"><PatientLayout /></RoleRoute></PrivateRoute>}>
        <Route index element={<Home />} />
        <Route path="after-school" element={<WearableReplay />} />
        <Route path="chat" element={<Chat />} />
        <Route path="chat/:conversationId" element={<Chat />} />
        <Route path="socratic" element={<Navigate to="/chat" replace />} />
        <Route path="companions" element={<Companions />} />
        <Route path="healing" element={<Healing />} />
        <Route path="companion" element={<LegacyCompanionRedirect />} />
        <Route path="assessment" element={<Navigate to="/profile" replace />} />
        <Route path="anxiety" element={<Navigate to="/profile" replace />} />
        <Route path="growth" element={<MyGrowth />} />
        <Route path="profile" element={<Profile />} />
        <Route path="twin" element={<MyDigitalTwin />} />
        <Route path="experts" element={<Experts />} />
        <Route path="experts/room/:bookingId" element={<PatientRoom />} />
        <Route path="settings" element={<Settings />} />
        {/* 旧路由重定向 */}
        <Route path="treehole" element={<Navigate to="/companions" replace />} />
        <Route path="community" element={<Navigate to="/companions" replace />} />
        <Route path="achievements" element={<Navigate to="/growth" replace />} />
        <Route path="sleep" element={<Navigate to="/healing" replace />} />
        <Route path="feedback" element={<Navigate to="/settings" replace />} />
        <Route path="treatment" element={<Navigate to="/chat" replace />} />
        <Route path="learning" element={<Navigate to="/healing" replace />} />
      </Route>

      {/* 咨询师端 */}
      <Route path="/consultant" element={<PrivateRoute><RoleRoute role="CONSULTANT"><ConsultantLayout /></RoleRoute></PrivateRoute>}>
        <Route index element={<ConsultantDashboard />} />
        <Route path="crisis" element={<ConsultantCrisisTodo />} />
        <Route path="appointments" element={<ConsultantAppointments />} />
        <Route path="consultations" element={<ConsultantConsultations />} />
        <Route path="consultations/:bookingId" element={<ConsultantRoom />} />
        <Route path="profiles" element={<ConsultantProfiles />} />
        <Route path="settings" element={<ConsultantSettings />} />
      </Route>

      {/* 管理后台 */}
      <Route path="/admin" element={<PrivateRoute><RoleRoute role="ADMIN"><AdminLayout /></RoleRoute></PrivateRoute>}>
        <Route index element={<Dashboard />} />
        <Route path="users" element={<AdminUsers />} />
        <Route path="consultants" element={<AdminConsultants />} />
        <Route path="review" element={<AdminReview />} />
        <Route path="crisis" element={<AdminCrisis />} />
        <Route path="feedback" element={<AdminFeedback />} />
      </Route>

      <Route path="*" element={<Navigate to="/" />} />
      </Routes>
      </Suspense>
    </>
  );
}
