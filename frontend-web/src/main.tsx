import React from "react";
import ReactDOM from "react-dom/client";
import { createBrowserRouter, RouterProvider } from "react-router-dom";
import AppShell from "./components/AppShell";
import ChatPage from "./pages/ChatPage";
import MemoriesPage from "./pages/MemoriesPage";
import DiagnosticsPage from "./pages/DiagnosticsPage";
import GraphPage from "./pages/GraphPage";
import DashboardPage from "./pages/DashboardPage";
import "./index.css";

const router = createBrowserRouter([
  {
    path: "/",
    element: <AppShell />,
    children: [
      { index: true, element: <ChatPage /> },
      { path: "memories", element: <MemoriesPage /> },
      { path: "diagnostics", element: <DiagnosticsPage /> },
      { path: "graph", element: <GraphPage /> },
      { path: "dashboard", element: <DashboardPage /> },
    ],
  },
]);

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <RouterProvider router={router} />
  </React.StrictMode>,
);
