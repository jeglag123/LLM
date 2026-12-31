import React from "react";
import ReactDOM from "react-dom/client";
import { createBrowserRouter, RouterProvider } from "react-router-dom";
import AppShell from "./components/AppShell";
import ChatPage from "./pages/ChatPage";
import MemoriesPage from "./pages/MemoriesPage";
import DiagnosticsPage from "./pages/DiagnosticsPage";
import Placeholder from "./pages/Placeholder";
import "./index.css";

const router = createBrowserRouter([
  {
    path: "/",
    element: <AppShell />,
    children: [
      { index: true, element: <ChatPage /> },
      { path: "memories", element: <MemoriesPage /> },
      { path: "diagnostics", element: <DiagnosticsPage /> },
      {
        path: "graph",
        element: <Placeholder title="记忆图谱" desc="交互式神经记忆图谱：点击节点调用后端 BFS 多跳激活扩散，按层级与时间筛选。将在 Step 5 上线。" api="GET /api/graph · POST /api/graph/activate" />,
      },
      {
        path: "dashboard",
        element: <Placeholder title="遗忘与评测看板" desc="遗忘曲线交互实验室（τ / α / θ 实时调节）与五信号消融实验看板。将在 Step 5 上线。" api="GET /api/forgetting/simulate · GET /api/evaluation/reports" />,
      },
    ],
  },
]);

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <RouterProvider router={router} />
  </React.StrictMode>,
);
