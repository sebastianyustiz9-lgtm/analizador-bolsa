"""Revisa que los robots de cada día hayan terminado bien. Si uno no arrancó o falló, lo lanza de nuevo (hasta 3 veces por día)."""
import datetime as dt, json, os, subprocess
R, U = os.environ["GITHUB_REPOSITORY"], dt.timezone.utc
def gh(*a): return subprocess.run(["gh", *a], capture_output=True, text=True, check=True).stdout
def limite(h, m, ahora):
    """Último día hábil a esa hora que ya pasó, con 40 minutos de espera para que arranque por su cuenta."""
    t = ahora.replace(hour=h, minute=m, second=0, microsecond=0)
    while t.weekday() > 4 or t + dt.timedelta(minutes=40) > ahora: t -= dt.timedelta(days=1)
    return t
def decide(runs, lim):
    v = [r for r in runs if dt.datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")) >= lim]
    if any(r["status"] != "completed" for r in runs): return "en marcha"
    if any(r["conclusion"] == "success" for r in v): return "bien"
    return "falló 3 veces" if len(v) >= 3 else "lanzar"
if __name__ == "__main__":
    mal = False
    for w, h, m in (("futuros.yml", 21, 52), ("analizar.yml", 22, 17)):
        lim = limite(h, m, dt.datetime.now(U)); q = decide(json.loads(gh("api", f"repos/{R}/actions/workflows/{w}/runs?per_page=20"))["workflow_runs"], lim)
        print(w, "desde", lim.isoformat(), "->", q)
        if q == "lanzar": gh("workflow", "run", w, "-R", R, "--ref", "main")
        mal |= q.startswith("falló")
    if mal: raise SystemExit("Un robot falló 3 veces: hay que revisarlo")   # GitHub avisa por correo
