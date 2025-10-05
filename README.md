# ops-scripts

One-off operational scripts for SolarAI / EcoFlow data workflows and other utilities.

## prom_month_export.py

Export a month (or arbitrary date range) of Prometheus EcoFlow metrics to CSV/Parquet, plus a monthly summary and manifest. Includes a --mock mode for testing without a live Prometheus.

Default metrics exported:

- pv_input_w → ecoflow_pv_input_watts
- load_power_w → ecoflow_load_power_watts
- grid_import_w → ecoflow_grid_import_watts
- grid_export_w → ecoflow_grid_export_watts
- battery_soc_pct → ecoflow_battery_soc_percent

Outputs per run:

- Per metric: raw and hourly aggregated time series (CSV + Parquet)
- monthly_summary.csv with kWh + KPIs (self-consumption, grid share, avg SoC)
- manifest.json capturing run parameters and artifacts

### Setup

Recommended: create a virtual environment and install deps.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### Usage (Mock mode)

Run without Prometheus to validate outputs and folder structure.

```bash
python3 prom_month_export.py \
  --start 2025-08-01 \
  --end   2025-08-31 \
  --step 60s \
  --tz America/Denver \
  --mock
```

Outputs will be written to out/2025-08/...

### Usage (Prometheus)

```bash
python3 prom_month_export.py \
  --prom-url http://localhost:9090 \
  --start 2025-08-01 \
  --end   2025-08-31 \
  --step 60s \
  --tz America/Denver
```

Notes:

- --metrics can customize which Prometheus metric names to query (comma-separated). Unknown names use the same string as the output basename.
- End date is inclusive when dates are provided (00:00-23:59:59 in the selected timezone).
- Parquet files require pyarrow (already included in requirements).

### Connecting via Ingress/VIP

If Prometheus is exposed behind an Ingress or VIP by hostname and you’re connecting via IP:

- Set the Host header so the Ingress routes correctly:

```bash
  --prom-url http://<vip> --host-header prometheus.example.com
```

- If Prometheus is under a path prefix (e.g., /prometheus):

```bash
  --base-path /prometheus
```

- For HTTPS with self-signed/internal certs:

```bash
  --prom-url https://<vip> --insecure
```

- If auth is required:

```bash
  --bearer-token "$PROM_BEARER_TOKEN"
```

Grafana Cloud / hosted Prometheus often uses Basic Auth and a path prefix, e.g. `https://<region>.grafana.net/api/prom`.

```bash
  --prom-url https://<region>.grafana.net \
  --base-path /api/prom \
  --basic-user "$PROM_BASIC_USER" \
  --basic-pass "$PROM_BASIC_PASS"
```

### Environment-based config (dev/prod)

You can keep connection and metric settings in TOML files under `config/` and select them with `--env` or `--config`.

- Default locations:
  - `config/prom_export.dev.toml`
  - `config/prom_export.prod.toml`

Example:

```bash
python3 prom_month_export.py \
  --env dev \
  --start 2025-09-15 \
  --end   2025-09-30
```

CLI flags always override config values. If a CLI flag equals its built-in default, the value from config may be used (e.g., metrics list).

Auth resolution order: `--bearer-token` > `PROM_BEARER_TOKEN` env > `bearer_token_file` in TOML (or `PROM_BEARER_TOKEN_FILE`).
Basic auth resolution: `--basic-user/--basic-pass` > `PROM_BASIC_USER/PROM_BASIC_PASS` env > `basic_pass_file` in TOML (or `PROM_BASIC_PASS_FILE`).

Example (VIP + Host header + base path):

```bash
python3 prom_month_export.py \
  --prom-url http://192.168.2.100 \
  --host-header prometheus.olympusdrive.com \
  --base-path /prometheus \
  --start 2025-08-01 \
  --end   2025-08-31 \
  --step 60s \
  --tz America/Denver \
  --timeout 30 \
  --chunk-days 5
```

### Next steps

1) Run the script for a test month (e.g., August 2025) and confirm outputs land in out/.
2) Analyze seasonality, clipping, charge windows, and grid-avoid opportunities using the CSV/Parquet outputs.
3) Add more scripts to this repo as needed.
