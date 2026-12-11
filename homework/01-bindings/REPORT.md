# ДЗ-1. Python-пакет с C++-биндингами

`from tensor_ops import mac` импортирует функцию из расширения на C++17. В чистом окружении у установленного wheel прошли 40 выданных и 4 собственных теста.

## Контракт функции

`mac(a, b, c)` принимает три массива NumPy одинаковой формы с тремя осями. Каждый массив должен иметь тип `float64` с порядком байтов машины и флаги `C_CONTIGUOUS` и `ALIGNED`. Входы могут быть доступны только для чтения или ссылаться на одну область памяти.

Биндинг проверяет все три аргумента и выделяет новый C-contiguous массив той же формы и типа. Ядро за один проход вычисляет `out[i] = a[i] * b[i] + c[i]`. Если одна из осей нулевая, функция возвращает пустой результат после проверки входов. Список или неверный тип элементов дают `TypeError`. Нарушение требований к форме, числу осей или расположению в памяти даёт `ValueError`. Численные тесты покрывают конечные значения умеренной величины с допусками `rtol=1e-12` и `atol=1e-12`.

## Сборка

Проверено на macOS 15.7.3, arm64, CPython 3.13.13, Apple Clang 17.0.0. Для сборки использованы build 1.6.1, scikit-build-core 1.0.3, pybind11 3.1.0, CMake 4.4.3 и Ninja 1.13.2. Единственная зависимость пакета при исполнении — NumPy 2.5.3. pytest 9.1.1 нужен для запуска тестов.

Команды рассчитаны на запуск из корня репозитория.

```bash
cd homework/01-bindings
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check

python -m build example --outdir example/dist
python -m pip install --force-reinstall example/dist/*.whl
python -c 'from binding_demo import add; print(add(2.0, -3.5))'
python -m pytest example/tests -q

python -m build starter --outdir starter/dist
python -m pip install --force-reinstall starter/dist/*.whl
python -m pip check
python -m pytest tests student_tests -q
shasum -a 256 starter/dist/*.whl
```

Пример вернул `-1.5`, его тест прошёл. Команда `build` собрала wheel решения из sdist. Для проверенного файла `shasum` вывел следующее.

```text
53eb188a47249f60c33a3c08defef359e0dd3f89226f8bcf860493a0e370a089  starter/dist/mlops_tensor_ops-0.1.0-cp313-cp313-macosx_15_0_arm64.whl
```

## Установка и проверка вне исходников

Следующие команды выполняются из `homework/01-bindings`. Временный каталог получает только тесты и новый venv. Команде установки переданы wheel и pytest. NumPy установился по записи `Requires-Dist: numpy==2.5.3` в метаданных wheel.

```bash
hw_root="$PWD"
hw_receiver=$(mktemp -d)
python3.13 -m venv "$hw_receiver/venv"
env -u PYTHONPATH "$hw_receiver/venv/bin/python" -m pip install \
  pytest==9.1.1 "$hw_root"/starter/dist/*.whl
cp -R tests student_tests "$hw_receiver/"
(
  cd "$hw_receiver"
  unset PYTHONPATH
  "$hw_receiver/venv/bin/python" -m pip check
  "$hw_receiver/venv/bin/python" -m pytest tests student_tests -q
  "$hw_receiver/venv/bin/python" -c 'import tensor_ops._core as m; print(m.__file__)'
  "$hw_receiver/venv/bin/python" -m pip list
)
```

### Вывод контрольного прогона

```text
No broken requirements found.
............................................                             [100%]
44 passed in 1.21s
/private/var/folders/9z/f67hvcx54rb8dl829qk4w1th0000gn/T/tmp.PqKILHyzd4/venv/lib/python3.13/site-packages/tensor_ops/_core.cpython-313-darwin.so

Package          Version
---------------- -------
iniconfig        2.3.1
mlops-tensor-ops 0.1.0
numpy            2.5.3
packaging        26.4
pip              26.1
pluggy           1.7.0
Pygments         2.21.0
pytest           9.1.1
```

## Собственные тесты

| Случай | Что проверяется |
|---|---|
| Три перекрывающихся среза со сдвигом | Каждый указатель читается со своего начала. Ожидаемые четыре значения посчитаны вручную. |
| Пустые массивы форм `(2, 0, 3)` и `(2, 0, 1)` | Число элементов у всех равно нулю, но несовпадение форм даёт `ValueError`. |
| Один read-only массив передан трижды | Результат корректен, а запись в него сохраняет исходные значения. |
| Копия объекта `dtype("float64")` | Функция принимает массив с эквивалентным описанием типа. |

Последний тест проверен на отдельной сборке, где сравнение dtype заменено с `.equal()` на `.is()`. Вызов с `np.dtype("float64", copy=True)` упал с `TypeError: expected native-endian float64`. Причина в том, что `.is()` сравнивает идентичность объектов. С `.equal()` тот же вызов вернул ожидаемое значение `6.0`.