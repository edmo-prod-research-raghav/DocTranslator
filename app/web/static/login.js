/* Login page client.
 *
 * Posts the credentials to POST /api/v1/auth/login as form data (the endpoint
 * takes Form fields). On success the server sets the httpOnly session cookie and
 * we navigate to the app; on 401 we show a generic inline error. The cookie is
 * set by the server -- this script never sees or stores a token.
 */

const form = document.getElementById("login-form");
const errorBox = document.getElementById("login-error");
const btn = document.getElementById("login-btn");
const icon = document.getElementById("login-icon");
const label = document.getElementById("login-label");

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function setBusy(on) {
  btn.disabled = on;
  icon.textContent = on ? "progress_activity" : "login";
  icon.classList.toggle("spin-slow", on);
  label.textContent = on ? "Signing in…" : "Sign in";
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  errorBox.classList.add("hidden");
  setBusy(true);

  const body = new FormData();
  body.append("username", document.getElementById("username").value);
  body.append("password", document.getElementById("password").value);

  try {
    const response = await fetch("/api/v1/auth/login", { method: "POST", body });
    if (response.ok) {
      location.href = "/";
      return;
    }
    let detail = "Invalid username or password.";
    try {
      const data = await response.json();
      if (data && data.detail) detail = data.detail;
    } catch (_) { /* non-JSON error body: keep the default message */ }
    showError(detail);
  } catch (err) {
    showError("Could not reach the server. Please try again.");
  } finally {
    setBusy(false);
  }
});
