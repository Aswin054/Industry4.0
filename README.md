# AI-Enabled Overhead Accumulator SCADA — Web App

This is a Streamlit web port of your Tkinter desktop app with AI-enabled PID metrics, anomaly detection, and a digital twin.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Render

1. Push these files to a public GitHub repo:
   - `app.py`
   - `requirements.txt`
   - `render.yaml` (optional but recommended)

2. On Render:
   - New → Web Service → Connect your repo
   - Render auto-detects `render.yaml`, or set:
     - Build Command: `pip install -r requirements.txt`
     - Start Command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

3. Click **Create Web Service**.

## Notes

- GIF/MP4 recording and sound alerts from the desktop version are omitted in the web version.
- Data is logged to `scada_data.db` (SQLite). On Render, this lives on the ephemeral disk—use a persistent disk if needed.
- Charts are interactive via Plotly; exports available as CSV/JSON.