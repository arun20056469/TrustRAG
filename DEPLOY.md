# Deploy TrustRAG to a public URL

**Recommended host: [Streamlit Community Cloud](https://share.streamlit.io)** — free, permanent
`*.streamlit.app` URL, native Streamlit support, and a secrets manager for the Groq key.

> Alternatives rejected:
> - **Hugging Face Spaces** no longer offers free compute Spaces (Streamlit/Gradio/Docker require a paid plan as of 2026).
> - **Render / Railway / Koyeb free tiers** give 512 MB RAM, which is not enough for `sentence-transformers` + FAISS.
> - **GitHub Pages** only serves static files, not a Python app.
> - **Cloudflare/ngrok tunnels** are temporary and die when your PC sleeps — fine for a quick preview, not for submission.

---

## Prerequisites

- The public GitHub repo: <https://github.com/arun20056469/TrustRAG>
- Your Groq API key from <https://console.groq.com/keys>
- A free Streamlit Community Cloud account (sign in with GitHub)

---

## Deploy (about 2 minutes)

1. Open the prefilled deploy link:

   <https://share.streamlit.io/deploy?repository=arun20056469/TrustRAG&branch=main&mainModule=app.py>

2. Click **Continue with GitHub** and authorize Streamlit (first time only).

3. Confirm the form:
   - **Repository:** `arun20056469/TrustRAG`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** choose a subdomain, e.g. `trustrag-arun` → `https://trustrag-arun.streamlit.app`

4. Open **Advanced settings**:
   - **Python version:** `3.11` (3.12 also works; 3.11 is the safest for `faiss-cpu` and `torch`)
   - **Secrets** — paste exactly this TOML and replace the key:

     ```toml
     GROQ_API_KEY = "gsk_your_real_key_here"
     GROQ_MODEL = "qwen/qwen3.8-27b"
     ```

     Do **not** commit `.env`; the cloud app reads only these secrets.

5. Click **Deploy!**

6. Wait for the build (first time: 3–8 minutes while `torch` and `sentence-transformers` install).

7. Open your `https://<subdomain>.streamlit.app` URL.

---

## First-run behaviour

- The first page load downloads `all-MiniLM-L6-v2` (~90 MB) and builds the FAISS index.
  This can take **30–90 seconds**; later loads are fast.
- Free apps **sleep after 12 hours without traffic**. The first visit after sleep takes a
  few seconds to wake, then the pipeline rebuilds.
- The app is **public**: anyone with the link can ask questions and consume your Groq quota.
  Share it only with the reviewer. Rotate the Groq key afterwards if needed.
- Secrets are never sent to the browser; the key lives only in the Streamlit Cloud runtime.

---

## Verify the deployment (same checks as the local runbook)

| Question | Expected |
|---|---|
| `How do I reset my password?` | answer citing `[rec-0000]` |
| `Can I get my money back on an annual subscription?` | refund policy citing `[rec-0005]` |
| `What is the warranty for SKU-1042?` | 24-month warranty citing `[rec-0011]` |
| `What does ERR-503 mean?` | overload explanation citing `[rec-0007]` |
| `Who won the 2022 FIFA World Cup?` | exactly `I could not find this information in the provided dataset.` |
| `Do you offer student discounts?` | same exact fallback |

Also check the **📊 Dataset quality** tab (27 / 27 / 0 / 0) and **🧪 Evaluation** tab
(16/16, pass rate 1.0).

---

## Updating the app

Streamlit Community Cloud watches the `main` branch. After any `git push`, the app
redeploys automatically. No manual upload needed.

```powershell
git add -A
git commit -m "Update app"
git push origin main
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Build fails on `faiss-cpu` | Set Python version to **3.11** in app settings and reboot |
| Build fails downloading `torch` | Reboot the app; transient network issue |
| `ModuleNotFoundError: trustrag` | Ensure `app.py` is the main file; it adds `src/` to `sys.path` |
| "The answer service is temporarily unavailable" | Groq secret missing/invalid or model retired — check the secret and that `GROQ_MODEL` is available |
| App shows offline demo warning | `GROQ_API_KEY` secret was not applied — add it and reboot |
| App is slow on first question | Model download + index build; wait once, then it is fast |
| App asleep | Visit the URL; it wakes automatically |
| Blank page / connection error | Open **Manage app → Logs** and check the traceback |

---

## What to send to the reviewer

Send the deployed URL plus the GitHub repo:

- **Live app:** `https://<your-subdomain>.streamlit.app`
- **Source code:** <https://github.com/arun20056469/TrustRAG>
- **Demo video:** <https://github.com/arun20056469/TrustRAG/blob/main/videos/trustrag_demo_video_4.mp4>
