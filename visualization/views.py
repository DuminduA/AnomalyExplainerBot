from django.contrib.auth.decorators import login_required
from django.shortcuts import render

from explainer.bertviz_service import select_pair, neighbours, build_views, token_counts
from explainer.captum_service import visualize_pair_attribution, top_tokens


def _pair_context(request, pair):
    prev_id, next_id, position, total = neighbours(pair)
    n_line, n_ctx_shown, n_ctx_total = token_counts(pair)
    return {
        "pair": pair,
        "label": "Anomaly" if pair.pred == 1 else "Normal",
        "prev_id": prev_id,
        "next_id": next_id,
        "position": position,
        "total": total,
        "n_line": n_line,
        "n_ctx_shown": n_ctx_shown,
        "n_ctx_total": n_ctx_total,
    }


def _find_pair(request):
    anomaly_finder_id = request.session.get("anomaly_finder_id")
    if not anomaly_finder_id:
        return None
    return select_pair(anomaly_finder_id, request.GET.get("pair"), request.GET.get("block"))


@login_required
def bert_attention_view(request):
    pair = _find_pair(request)
    if pair is None:
        return render(request, "visualizations/bertviz.html",
                      {"error": "No classified lines found. Upload a log file and click Find anomalies first."})

    all_layers = request.GET.get("layers") == "all"
    head_html, model_html, layers = build_views(pair, all_layers=all_layers)
    context = _pair_context(request, pair)
    context.update({
        "head_view": head_html,
        "model_view": model_html,
        "standout_layers": layers,
        "all_layers": all_layers,
        "report": pair.attention_report,
    })
    return render(request, "visualizations/bertviz.html", context)


@login_required
def captum_attention_view(request):
    pair = _find_pair(request)
    if pair is None:
        return render(request, "visualizations/captum.html",
                      {"error": "No classified lines found. Upload a log file and click Find anomalies first."})

    attribution, html = visualize_pair_attribution(pair)
    context = _pair_context(request, pair)
    towards_anomaly, towards_normal = top_tokens(attribution)
    output_diff = attribution.output_diff or 0.0
    rel_error = abs(attribution.delta) / abs(output_diff) * 100 if output_diff else None
    context.update({"attribution": attribution, "captum_html": html, "rel_error": rel_error,
                    "output_diff": output_diff,
                    "towards_anomaly": towards_anomaly, "towards_normal": towards_normal,
                    "line_share_pct": round(attribution.line_share * 100),
                    "context_share_pct": 100 - round(attribution.line_share * 100)})
    return render(request, "visualizations/captum.html", context)
