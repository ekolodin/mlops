# HW01 — дополнение к отчёту (по замечанию ревью)

> «В отчёт стоит добавить точные команды и фактический путь `_core` из проверки чистой установки.»

Основной отчёт — в описании PR #20 (сборка на macOS 15.7.9 arm64). Ниже — повторная
проверка того же кода из чистого клона ветки `hw01` с точными командами и их выводом.
Сборка и проверка выполнены на **одной** ОС и архитектуре: Linux x86_64,
в одноразовом контейнере `python:3.13-slim` (Debian 13.8).

## Окружение

| | |
|---|---|
| ОС / архитектура | Linux x86_64 (Debian 13.8, Docker) |
| Python | 3.13.18 |
| Компилятор | g++ (Debian 14.2.0-19) 14.2.0 |
| pybind11 / scikit-build-core | 3.1.0 / 1.0.3 |
| CMake / Ninja | 4.4.3 / 1.13.2 |
| NumPy | 2.5.3 |

Компилятор — единственное, что ставится в систему: `apt-get install -y g++`.

## 1. Сборка (env разработчика)

Из `homework/01-bindings`:

```bash
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check
python -m build starter --outdir starter/dist
python -m pip install --force-reinstall starter/dist/*.whl
python -m pip check
python -c 'import tensor_ops; print(tensor_ops.__file__)'
python -m pytest tests -q
deactivate
```

Вывод (сокращён до значимых строк):

```text
*** scikit-build-core 1.0.3 using CMake 4.4.3 (wheel)
-- The CXX compiler identification is GNU 14.2.0
-- Found pybind11: /tmp/build-env-6xvrqwtu/lib/python3.13/site-packages/pybind11/include (found version "3.1.0")
[1/3] Building CXX object CMakeFiles/_core.dir/cpp/kernel.cpp.o
[2/3] Building CXX object CMakeFiles/_core.dir/cpp/bindings.cpp.o
[3/3] Linking CXX shared module _core.cpython-313-x86_64-linux-gnu.so
-- Installing: /tmp/tmpap9zczrd/wheel/platlib/tensor_ops/_core.cpython-313-x86_64-linux-gnu.so
Successfully built mlops_tensor_ops-0.1.0.tar.gz and mlops_tensor_ops-0.1.0-cp313-cp313-linux_x86_64.whl
No broken requirements found.
/work/.venv/lib/python3.13/site-packages/tensor_ops/__init__.py
40 passed in 0.15s
```

Wheel собран из sdist (`python -m build` по умолчанию сначала делает sdist): в сборку
попали оба C++-файла, `kernel.cpp` и `bindings.cpp`.

## 2. Имя и SHA-256 проверенного wheel

```bash
python -c 'from pathlib import Path; import hashlib; wheels = list(Path("starter/dist").glob("*.whl")); assert len(wheels) == 1, "Use a directory containing exactly one wheel"; p = wheels[0]; print(p.name, hashlib.sha256(p.read_bytes()).hexdigest())'
```

```text
mlops_tensor_ops-0.1.0-cp313-cp313-linux_x86_64.whl 3e9ae34d875b2058398b31c079986655b65a1429f85b11783d8f6bf77f39f2b9
```

## 3. Чистая установка (env получателя)

Новый env без `requirements-dev.txt`, без ручной установки NumPy, без `--no-deps`
и без `--system-site-packages`. В каталог получателя копируются только тесты.

```bash
hw_root="$PWD"
hw_receiver=$(mktemp -d)
python3.13 -m venv "$hw_receiver/venv"
env -u PYTHONPATH "$hw_receiver/venv/bin/python" -m pip install \
  pytest==9.1.1 "$hw_root"/starter/dist/*.whl
cp -R tests student_tests "$hw_receiver/"
(
  cd "$hw_receiver"
  env -u PYTHONPATH "$hw_receiver/venv/bin/python" -m pip check
  env -u PYTHONPATH "$hw_receiver/venv/bin/python" -m pytest tests student_tests -q
  env -u PYTHONPATH "$hw_receiver/venv/bin/python" -c 'import tensor_ops._core as m; print(m.__file__)'
  env -u PYTHONPATH "$hw_receiver/venv/bin/python" -m pip list
)
```

Вывод:

```text
+ hw_receiver=/tmp/tmp.j7W0ysczNC
+ env -u PYTHONPATH /tmp/tmp.j7W0ysczNC/venv/bin/python -m pip check
No broken requirements found.
+ env -u PYTHONPATH /tmp/tmp.j7W0ysczNC/venv/bin/python -m pytest tests student_tests -q
...............................................                          [100%]
47 passed in 0.20s
+ env -u PYTHONPATH /tmp/tmp.j7W0ysczNC/venv/bin/python -c 'import tensor_ops._core as m; print(m.__file__)'
/tmp/tmp.j7W0ysczNC/venv/lib/python3.13/site-packages/tensor_ops/_core.cpython-313-x86_64-linux-gnu.so
+ env -u PYTHONPATH /tmp/tmp.j7W0ysczNC/venv/bin/python -m pip list
Package          Version
---------------- -------
iniconfig        2.3.1
mlops-tensor-ops 0.1.0
numpy            2.5.3
packaging        26.4
pip              26.2.2
pluggy           1.7.0
Pygments         2.21.0
pytest           9.1.1
```

## Итог проверки

- **Фактический путь `_core`:**
  `/tmp/tmp.j7W0ysczNC/venv/lib/python3.13/site-packages/tensor_ops/_core.cpython-313-x86_64-linux-gnu.so` —
  модуль загружен из `site-packages` нового env, а не из `starter/` или исходников C++.
- 47 тестов прошли: 40 выданных (`tests/`) и 7 собственных (`student_tests/`).
- `pip check`: `No broken requirements found.`
- NumPy 2.5.3 установился автоматически из runtime-зависимостей wheel
  (`dependencies = ["numpy==2.5.3"]`).
- В env получателя нет `build`, `scikit-build-core`, `pybind11`, `cmake` и `ninja`:
  это build-зависимости, они нужны только при сборке. Для работы нужен один NumPy.
