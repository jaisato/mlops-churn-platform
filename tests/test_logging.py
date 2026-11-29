import json
import logging
import sys

import pytest

from churn.logging_conf import UVICORN_LOGGERS, JsonFormatter, configure_logging, request_id_var


def _record(msg="hola %s", args=("mundo",), level=logging.INFO, exc_info=None):
    record = logging.LogRecord(
        name="churn.test",
        level=level,
        pathname=__file__,
        lineno=1,
        msg=msg,
        args=args,
        exc_info=exc_info,
    )
    record.created = 1_700_000_000.5  # 2023-11-14T22:13:20.5Z
    return record


def test_formato_json_con_campos_basicos():
    payload = json.loads(JsonFormatter().format(_record()))
    assert payload == {
        "ts": "2023-11-14T22:13:20.500000+00:00",
        "level": "INFO",
        "logger": "churn.test",
        "msg": "hola mundo",
    }


def test_timestamp_es_el_del_evento_no_el_del_formateo():
    """Dos formateos del mismo record deben dar el mismo ts (viene de record.created)."""
    record = _record()
    a = json.loads(JsonFormatter().format(record))["ts"]
    b = json.loads(JsonFormatter().format(record))["ts"]
    assert a == b == "2023-11-14T22:13:20.500000+00:00"


def test_incluye_traza_de_excepcion():
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        import sys

        record = _record(msg="fallo", args=(), level=logging.ERROR, exc_info=sys.exc_info())
    payload = json.loads(JsonFormatter().format(record))
    assert payload["level"] == "ERROR"
    assert "RuntimeError: boom" in payload["exc"]


def test_mensajes_no_ascii_se_conservan():
    payload = json.loads(JsonFormatter().format(_record(msg="señal año ñ", args=())))
    assert payload["msg"] == "señal año ñ"


def test_incluye_campos_extra_y_request_id_del_record():
    record = _record(msg="acceso", args=())
    record.request_id = "req-1"
    record.http = {"method": "GET", "status": 200}
    payload = json.loads(JsonFormatter().format(record))
    assert payload["request_id"] == "req-1"
    assert payload["http"] == {"method": "GET", "status": 200}
    assert "args" not in payload and "levelno" not in payload  # atributos estandar fuera


def test_request_id_del_contexto_cuando_el_record_no_lo_trae():
    token = request_id_var.set("ctx-9")
    try:
        payload = json.loads(JsonFormatter().format(_record()))
    finally:
        request_id_var.reset(token)
    assert payload["request_id"] == "ctx-9"
    assert "request_id" not in json.loads(JsonFormatter().format(_record()))


def test_valores_no_serializables_se_convierten_a_texto():
    record = _record(msg="x", args=())
    record.ruta = __import__("pathlib").Path("/tmp/a")
    assert json.loads(JsonFormatter().format(record))["ruta"] == "/tmp/a"


@pytest.fixture()
def root_logger_restaurado():
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield root
    root.handlers, root.level = handlers, level
    root.setLevel(level)


def test_configure_logging_instala_un_unico_handler_json(root_logger_restaurado):
    configure_logging("debug")
    root = root_logger_restaurado
    assert root.level == logging.DEBUG
    assert len(root.handlers) == 1
    assert isinstance(root.handlers[0].formatter, JsonFormatter)

    configure_logging("WARNING")  # idempotente: no acumula handlers
    assert len(root.handlers) == 1
    assert root.level == logging.WARNING


def test_configure_logging_escribe_en_stdout_salvo_que_se_pida_otro_flujo(root_logger_restaurado):
    configure_logging("INFO")
    assert root_logger_restaurado.handlers[0].stream is sys.stdout
    configure_logging("INFO", stream=sys.stderr)  # CLIs que reservan stdout para su resultado
    assert root_logger_restaurado.handlers[0].stream is sys.stderr
    assert isinstance(root_logger_restaurado.handlers[0].formatter, JsonFormatter)


def test_configure_logging_redirige_uvicorn_al_formato_json(root_logger_restaurado):
    for name in UVICORN_LOGGERS:
        logging.getLogger(name).addHandler(logging.NullHandler())
        logging.getLogger(name).propagate = False
    configure_logging("INFO")
    for name in UVICORN_LOGGERS:
        assert logging.getLogger(name).handlers == []
        assert logging.getLogger(name).propagate is True


@pytest.fixture()
def uvicorn_loggers_restaurados(root_logger_restaurado):
    """Guarda y repone handlers, nivel y propagacion de los loggers de uvicorn."""
    estado = {
        name: (
            list(logging.getLogger(name).handlers),
            logging.getLogger(name).propagate,
            logging.getLogger(name).level,
        )
        for name in UVICORN_LOGGERS
    }
    yield
    for name, (handlers, propagate, level) in estado.items():
        logger = logging.getLogger(name)
        logger.handlers, logger.propagate = handlers, propagate
        logger.setLevel(level)


def test_configure_logging_respeta_no_access_log_de_uvicorn(uvicorn_loggers_restaurados):
    """`uvicorn --no-access-log` (Dockerfile, `make run`) apaga uvicorn.access y la app lo
    reactivaba al importarse: cada peticion salia dos veces en el log (la linea JSON de la
    API y la de uvicorn), tambien los scrapes de /metrics y con CHURN_ACCESS_LOG=false."""
    import uvicorn

    # Config.__init__ configura el logging de uvicorn; despues se importa la app.
    uvicorn.Config(app="churn.serving.main:app", access_log=False)
    configure_logging("INFO")
    acceso = logging.getLogger("uvicorn.access")
    assert not acceso.hasHandlers()  # lo que uvicorn consulta para registrar cada peticion
    # El resto de uvicorn sigue redirigido al formato JSON.
    assert logging.getLogger("uvicorn.error").propagate is True
    assert logging.getLogger("uvicorn.error").handlers == []


def test_configure_logging_redirige_uvicorn_access_si_uvicorn_lo_deja_activo(
    uvicorn_loggers_restaurados,
):
    import uvicorn

    uvicorn.Config(app="churn.serving.main:app")  # access_log=True por defecto
    configure_logging("INFO")
    acceso = logging.getLogger("uvicorn.access")
    assert acceso.handlers == [] and acceso.propagate is True
    assert acceso.hasHandlers()  # via el handler JSON de la raiz
