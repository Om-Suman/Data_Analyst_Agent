"""Private worker entry point, launched with python -I."""
import base64
import io
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    if sys.platform == "linux":
        import resource
        for kind, limit in [(resource.RLIMIT_CPU, 35), (resource.RLIMIT_AS, 3 << 30),
                            (resource.RLIMIT_FSIZE, 128 << 20), (resource.RLIMIT_CORE, 0)]:
            resource.setrlimit(kind, (limit, limit))
    job = json.load(sys.stdin.buffer)
    analysis = job["operation"] == "analysis"
    from modules.jobs import pack_frame, unpack_frame
    if analysis:
        from modules.executor import _execute_in_worker
    else:
        from modules.ingestion import parse_uploaded_file, validate_upload

    if sys.platform == "linux":
        from modules.isolation import restrict
        if os.getcwd() == "/app":
            import tempfile
            os.chdir(tempfile.mkdtemp())
            os.environ["TMPDIR"] = os.getcwd()
            tempfile.tempdir = os.getcwd()
        restrict(analysis)
    else:
        raise RuntimeError("Linux isolation required")

    if analysis:
        result = _execute_in_worker(job["code"], unpack_frame(job["frame"]))
        plots = []
        for fig in result.mpl_figures:
            image = io.BytesIO()
            fig.savefig(image, format="png")
            plots.append(base64.b64encode(image.getvalue()).decode())
        return dict(success=result.success, stdout=result.stdout, error=result.error,
                    seconds=result.execution_time, plots=plots,
                    tables={k: pack_frame(v) for k, v in result.dataframes.items()},
                    figures=[json.loads(fig.to_json()) for fig in result.figures])

    stream = io.BytesIO(base64.b64decode(job["content"], validate=True))
    stream.name = job["name"]
    validate_upload(stream)
    frame, meta, kind = parse_uploaded_file(stream)
    return dict(frame=pack_frame(frame) if frame is not None else None, meta=meta, kind=kind)


if __name__ == "__main__":
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):
        response = main()
    sys.stdout.buffer.write(json.dumps(response, default=str).encode())
