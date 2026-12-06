import { Link } from "react-router-dom";

export default function NotFound() {
  return (
    <main className="page">
      <div className="card empty">
        <h1>Page not found</h1>
        <p><Link to="/">Back to overview</Link></p>
      </div>
    </main>
  );
}
