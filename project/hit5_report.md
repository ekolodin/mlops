# Проверка Hit@5

**Hit@5 = 7/10 = 0.70.** Прогон выполнен через локальный Triton 2.75.0 на индексе из 100 000 описаний AG News.

Для каждого запроса до прогона зафиксирован один ожидаемый ID и пояснение в `hit5_queries.jsonl`. Запросы переформулированы своими словами. Их формулировки не совпали с заголовками или описаниями в каталоге.

| Запрос | Ожидаемые ID | Ответ Triton | Попадание |
| --- | --- | --- | --- |
| Police officer shocks a constrictor to rescue a Pennsylvania man | 1 | 20053, 1, 16618, 8872, 95423 | да |
| French footballer explains why he struck an opponent in the World Cup final | 2 | 97397, 37936, 93253, 26722, 27329 | нет |
| Sony pushes back the launch of its new console in Europe | 6 | 22811, 64433, 83186, 92807, 6 | да |
| An Argentine cook wins a Spanish competition with a seafood tapa | 9 | 9, 3828, 41425, 25225, 77089 | да |
| US lawmakers approve a $136 billion package of business tax changes | 12 | 38835, 38952, 83304, 21024, 53549 | нет |
| A tool for browsing more privately is accused of bundling advertising software | 12987 | 12987, 30117, 94259, 5249, 93420 | да |
| A sudden Sierra Nevada snowstorm traps hikers near Yosemite | 32517 | 32517, 67687, 43558, 10739, 98891 | да |
| Who gets shut out when Iowa picks its presidential candidates? | 42003 | 73066, 41077, 97298, 14868, 32676 | нет |
| Monsoon floods trigger rescue operations in Kashmir after homes collapse | 60001 | 60001, 78496, 32495, 64418, 29223 | да |
| Ancient objects near South Padre Island could reveal how early coastal communities lived | 71432 | 71432, 2663, 63998, 91787, 79256 | да |

## Разбор запроса про Айову

Запрос `Who gets shut out when Iowa picks its presidential candidates?` относится к статье `42003`. Она объясняет, что вечернее расписание кокусов и отсутствие заочного голосования мешают некоторым жителям участвовать.

На первом месте оказался `73066` о шансах кандидатов-демократов. Остальные результаты посвящены кампании, опросам или ожиданию итогов. Пять результатов совпали с запросом по штату и теме выборов. Ограничение на участие, о котором говорит ожидаемая статья, выражено в запросе общим оборотом `gets shut out`.

## Повторный запуск

Из папки проекта с запущенным Triton.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 .venv/bin/python check_hit5.py
```
