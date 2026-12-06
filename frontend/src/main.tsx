import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, RouterProvider } from "react-router-dom";
import Layout from "./components/Layout";
import Assess from "./pages/Assess";
import Batch from "./pages/Batch";
import Decisions from "./pages/Decisions";
import Fairness from "./pages/Fairness";
import ModelPage from "./pages/Model";
import Monitoring from "./pages/Monitoring";
import NotFound from "./pages/NotFound";
import Overview from "./pages/Overview";
import { applyTheme, loadTheme } from "./lib/theme";
import "./styles.css";

applyTheme(loadTheme());

const router = createBrowserRouter([
  {
    path: "/",
    element: <Layout />,
    children: [
      { index: true, element: <Overview /> },
      { path: "assess", element: <Assess /> },
      { path: "batch", element: <Batch /> },
      { path: "decisions", element: <Decisions /> },
      { path: "model", element: <ModelPage /> },
      { path: "fairness", element: <Fairness /> },
      { path: "monitoring", element: <Monitoring /> },
      { path: "*", element: <NotFound /> },
    ],
  },
]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <RouterProvider router={router} />
  </StrictMode>,
);
