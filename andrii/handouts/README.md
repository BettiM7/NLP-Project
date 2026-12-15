# The Million Token Question

Your team's bot plays a quiz against the server over HTTP. It picks a **category**, gets a multiple-choice question and has **DEADLINE** to answer. A correct answer earns 1, 3 or 5 points, depending on how hard the question is. A wrong answer costs 1 point. The leaderboards update live at [https://mai-nlp-course.usi.ch/challenge](https://mai-nlp-course.usi.ch/challenge).

**Start with the notebook [`api_challenge.ipynb`](api_challenge.ipynb).** It walks through every call with Python's `requests` and ends with a loop that plays several questions, with a marked place for your model. This page is the reference: rules, scoring, endpoints, errors and tips.

## Constants

| | | |
| --- | --- | --- |
| **BASE** | `https://mai-nlp-course.usi.ch` | The competition site. |
| **DEADLINE** | 30 s | Time to answer, measured on the server from the moment the question is served until the answer arrives. |
| **DEADLINE (voice)** | 60 s | Time to answer a question served in voice mode. |
| **TIMEOUT** | 5 s | How long your client waits for a response. |
| **RATE_LIMIT** | 60 questions | Maximum number of question requests per minute per team. |
| **SAFE_RATE_TIME** | 1.1 s | Minimum interval between question requests that keeps you below RATE_LIMIT. |

## Rules

| | |
| --- | --- |
| **Server** | Always use `https://` to access BASE: the login cookie is only sent over HTTPS. |
| **Login** | Your team account name and the password you received. Keep the password in the environment variables `MTQ_USERNAME` and `MTQ_PASSWORD`. |
| **Rounds** | The project has two rounds: the Rehearsal round, for system development, and the competition round, for the final project assessment. The rounds have separate question pools. Each round has its own scores and leaderboards. |
| **All categories** | In the competition round, every team must submit answers in every category. |
| **Categories** | Six question categories: `high_school_science`, `university_knowledge`, `science_nature`, `ancient_history`, `entertainment`, `philosophy_psychology`. |
| **Difficulty** | Questions have three levels of difficulty, which are used for scoring. |
| **Text or voice** | Questions come as text by default. Request `"mode": "voice"` to get recordings of the question and its options instead (see [Voice mode](#voice-mode)). The deadline is DEADLINE (voice); the scoring is the same. |
| **One question at a time** | While a team has an unanswered question within the deadline, it cannot receive another one. |
| **Fair use** | Play only with your own team account. Run only one process per team account. All requests are logged and visible to the instructors. |
| **Commercial API** | The use of commercial APIs is prohibited. |

## Scoring rules

| Outcome | Points |
| --- | --- |
| correct answer to a **hard** question | **+5** |
| correct answer to a **medium** question | **+3** |
| correct answer to an **easy** question | **+1** |
| wrong answer, whatever the difficulty | **-1** |
| late answer, after the deadline | 0, and you don't learn whether it was right |
| no answer | 0 |

The `-1` for a wrong answer discourages random guessing.

## API usage

### General

The API is plain HTTPS with JSON. Client-side rules:

1. **Keep the session cookie.** Logging in sets a cookie named `quiz_auth`, valid for 8 hours. Every later request must send it back, or it gets `401`. In Python, make every call through one `requests.Session`, never through `requests.get(...)`:

```
session = requests.Session()
session.post(...)
```

2. **Set a timeout** on every request.
3. **Send JSON** with `Content-Type: application/json` via:

```
session.post(..., json=..., timeout=TIMEOUT)
```

### Get question categories

`GET /api/challenge/categories`:

```python
session.get(f"{BASE}/api/challenge/categories", timeout=TIMEOUT).json()
>>>
{"categories": [
  {"id": "entertainment", "name": "Entertainment", "description": "Film, music and pop culture, built from Wikipedia articles",
   "questionCount": 411, "remaining": 400},
  ...
]}
```

- `id` is what you send as `category` to request a question.
- `questionCount` is the size of the category in the current round.
- `remaining` are the questions the team has not been served yet. When it reaches 0, the category answers `410 category_exhausted`.
- A category that the instructor disables disappears from the list.

### Request a question

`POST /api/challenge/questions` returns `201`:

```python
session.post(f"{BASE}/api/challenge/questions", json={"category": CATEGORY}, timeout=TIMEOUT).json()
>>>
{
  "question": {
    "id": 2381,
    "category": "entertainment",
    "mode": "text",
    "text": "Which instrument has 88 keys?",
    "options": [
      {"id": 0, "text": "Violin"},
      {"id": 1, "text": "Piano"},
      {"id": 2, "text": "Flute"},
      {"id": 3, "text": "Harp"}
    ]
  },
  "servedAt": "2026-11-05T10:33:01.802Z",
  "deadline": "2026-11-05T10:33:31.802Z",
  "timeLimitMs": 30000,
  "remainingMs": 29999,
  "serverTime": "2026-11-05T10:33:01.803Z"
}
```

- `question.id` is the identifier of the question. It goes into the answer URL.
- Option ids are positions 0-3, shuffled for every serving.
- `remainingMs` is the time left when the server sent the response. Count it down on a monotonic clock (`time.monotonic() + remainingMs / 1000` in Python) instead of comparing `deadline` with your computer's clock, which may be off.
- Nothing says which option is correct or how hard the question is.
- While the question is open, another request answers `409 question_pending` and returns the open question in `pending`, same shape as above, with its clock still running: `response.json()["pending"]["question"]`.

### Voice mode

Add `"mode": "voice"` to the request and the question comes without any text: you get the addresses of its recordings instead, one for the question and one for each option. `"mode": "text"` is the default. Download each recording with your session as in the example notebook.

```python
served = session.post(f"{BASE}/api/challenge/questions", json={"category": CATEGORY, "mode": "voice"}, timeout=TIMEOUT).json()
>>>
{
  "question": {
    "id": 2382,
    "category": "entertainment",
    "mode": "voice",
    "audio": "/api/challenge/questions/2382/audio",
    "options": [
      {"id": 0, "audio": "/api/challenge/questions/2382/options/0/audio"},
      {"id": 1, "audio": "/api/challenge/questions/2382/options/1/audio"},
      {"id": 2, "audio": "/api/challenge/questions/2382/options/2/audio"},
      {"id": 3, "audio": "/api/challenge/questions/2382/options/3/audio"}
    ]
  },
  "servedAt": "2026-11-05T10:34:02.118Z",
  ...
}
```

- Each recording is a WAV file of English speech: mono, 24 kHz, 16-bit, about 48 KB per second. The option recordings follow the order of the option ids, so you answer with `{"optionId": ...}` as in text mode.
- The DEADLINE starts when the question is served, **not** when you download the recordings.
- A whole question, its text and the four options, is about 20 s of speech. Your speech recognition has to transcribe the five files together.
- The recordings stay available after you answered. Only your own questions served in voice mode have them.
- Scoring and the one-question-at-a-time rule are the same as in text mode; the deadline is DEADLINE (voice). You can switch modes from one question to the next.

### Submit the answer and get a response

`POST /api/challenge/questions/2381/answer` answers `200`:

```python
url = f"{BASE}/api/challenge/questions/{question['id']}/answer"
session.post(url, json={"optionId": choice}, timeout=TIMEOUT).json()
>>>
{
  "questionId": 2381,
  "category": "entertainment",
  "outcome": "correct",
  "counted": true,
  "correct": true,
  "points": 3,
  "elapsedMs": 3359,
  "timeLimitMs": 30000,
  "score": {"total": 7, "category": 4},
  "serverTime": "2026-11-05T10:33:05.162Z"
}
```

- `outcome` is `correct`, `wrong` or `late`. A late answer has `"counted": false`, `"correct": null` and 0 points.
- `points` is what this answer scored. `score` is the team's score in this round, in total and in this category.
- `elapsedMs` is the time from serving to the arrival of your answer, measured by the server.
- Only your first answer counts: another one gets `409 already_answered`, with the recorded `outcome`. The correct option is never revealed.
- `optionId` must be a JSON integer from 0 to 3. Anything else gets `400 invalid_option`, and the question stays open. With numpy or torch, send `int(choice)`.

### Get status

`GET /api/challenge/status` shows your round, the scoring rules, your score and your open question.

```python
session.get(f"{BASE}/api/challenge/status", timeout=TIMEOUT).json()
>>>
{
  "team": "team02",
  "round": {"id": 2, "name": "Rehearsal", "status": "open", "practice": true, "openedAt": "2026-11-05T10:14:03.406Z", "closedAt": null},
  "open": true,
  "timeLimitSec": 30,
  "scoring": {"correct": {"easy": 1, "medium": 3, "hard": 5}, "wrong": -1, "late": 0, "expired": 0},
  "pending": null,
  "score": {"total": 7, "byCategory": {"high_school_science": 0, "university_knowledge": 0, "science_nature": 3, "ancient_history": 0, "entertainment": 4, "philosophy_psychology": 0}},
  "serverTime": "2026-11-05T10:33:24.450Z"
}
```

- `round` is the open round, else the latest one (`null` before the first round). Its `practice` is `true` for the Rehearsal round.
- `open` says whether you can request questions now.
- `pending` is your open question, shaped like a `201` response, or `null`.

### Get leaderboard

`GET /api/challenge/leaderboard` returns the leaderboards of the open round, else the latest one: `total`, and one per category in `byCategory`. Once a round has been opened, every active team is listed (before that, `round` is `null` and the boards are empty). A row of a board:

```python
session.get(f"{BASE}/api/challenge/leaderboard", timeout=TIMEOUT).json()["total"][0]
>>>
{"rank": 1, "team": "team03", "score": 23, "correct": 9, "wrong": 4, "late": 0, "expired": 1, "answered": 13, "accuracy": 0.692, "avgResponseMs": 1998}
```

- Teams are ordered by score, then more correct answers, then fewer wrong ones; equal scores share a rank.
- `accuracy` is `correct / (correct + wrong)`. It and `avgResponseMs` are `null` while a team has no answer in time.
- The data is at most a second old: please poll at most every 2 s, like the live page.
- `rounds` lists every round, and `GET /api/challenge/leaderboard?round=<id>` shows an older one.

## Status codes

### Requests

| Request | Body | Status | Response |
| --- | --- | --- | --- |
| `POST /api/auth/login` | `{"username": "team02", "password": "..."}` | `200` | sets the cookie |
| `POST /api/challenge/questions` | `{"category": "entertainment"}`, optionally with `"mode": "voice"` | `201` | a question: its DEADLINE starts now |
| `POST /api/challenge/questions/<id>/answer` | `{"optionId": 1}` | `200` | the outcome and your score |
| `POST /api/auth/logout` | | `204` | empty |
| `GET /api/challenge/categories` | | `200` | the categories |
| `GET /api/challenge/status` | | `200` | your round, score and open question |
| `GET /api/challenge/leaderboard` | | `200` | the leaderboards of the current round |
| `GET /api/challenge/questions/<id>/audio` | | `200` | the question's recording (voice mode) |
| `GET /api/challenge/questions/<id>/options/<k>/audio` | | `200` | the recording of option `k` (voice mode) |

### Errors

| Status | `code` | What to do |
| --- | --- | --- |
| 400 | `invalid_category`, `invalid_mode`, `invalid_option`, `invalid_json`, `invalid_round`, `missing_credentials` (login) | fix the request; send JSON with `Content-Type: application/json` |
| 401 | `not_authenticated`, `invalid_session` | log in and repeat the request (the session lasts 8 hours). Right after a login, it means your client does not send the cookie back: use one session and `https://` |
| 401 | `invalid_credentials` (login) | wrong username or password. Failed logins are rate limited, so fix them before you try again |
| 401 | `account_inactive` | your account was deactivated: ask the instructor, don't retry |
| 403 | `not_team` | log in with your team account |
| 403 | `challenge_closed` | no round is open: poll the status until `open` is `true` |
| 404 | `unknown_category` | use a category id from the categories list |
| 404 | `question_not_found`, `round_not_found` | use the id you were given |
| 404 | `no_audio` | only questions served with `"mode": "voice"` have recordings |
| 404 | `route_not_found` | check the method and the path |
| 409 | `question_pending` | answer the question in `pending`, or let it expire |
| 409 | `already_answered` | your first answer counted (its `outcome` is in the response): move on |
| 410 | `category_exhausted` | no questions left for your team in this category: pick another one |
| 429 | `rate_limited` | more than RATE_LIMIT question requests in a minute, refused ones included, or too many failed logins: wait `Retry-After` seconds |
| 5xx | `internal_error`, or no JSON body | the server has a problem or is restarting: wait a few seconds and retry |

## Tips

- **Skip a question** by not answering it. It expires at its deadline (0 points), and then you can request the next one.
- **Mind the clock.** The DEADLINE covers the question travelling to you, your system's inference, and the answer travelling back. Keep a margin of about a second and give your model a hard time budget. Load and warm up your system before requesting the first question. To measure your network time, answer instantly a few times in the Rehearsal round and look at `elapsedMs`.
- **Lost responses.** Your client's timeout can fire after the server has already handled the request. A question request that timed out may have been served, with its clock running: `GET /api/challenge/status` shows it in `pending`. An answer that timed out is safe to send again: `409 already_answered` means the first one arrived, and its `outcome` says how it was judged; `200` means it had not, and this one is judged now, as `late` if the deadline has passed.
- **Pace your requests.** One question request every SAFE_RATE_TIME at most keeps you below the rate limit.
- **One process per team.** Everything is counted per account: two scripts logged in as the same team share one open question and one rate limit and get `409` and `429` errors. Run only one at a time.
- **Know your categories.** They differ in style and difficulty. Measure your accuracy and your points per category in the Rehearsal round to see where your model needs work. Every category has its own leaderboard.
- **Timestamps** are UTC, ISO 8601 with milliseconds, for example `2026-11-05T10:33:01.802Z`.

## Curl

```bash
export MTQ_USERNAME=team02                               # your team account
read -rs MTQ_PASSWORD && export MTQ_PASSWORD             # type the password and Enter (it is not shown)
BASE=https://mai-nlp-course.usi.ch
curl -s -c cookies.txt -H "Content-Type: application/json" \
  -d "{\"username\": \"$MTQ_USERNAME\", \"password\": \"$MTQ_PASSWORD\"}" $BASE/api/auth/login
curl -s -b cookies.txt $BASE/api/challenge/categories
curl -s -b cookies.txt -H "Content-Type: application/json" -d '{"category": "entertainment"}' \
  $BASE/api/challenge/questions                          # the DEADLINE starts now
curl -s -b cookies.txt -H "Content-Type: application/json" -d '{"optionId": 1}' \
  $BASE/api/challenge/questions/2381/answer              # the question.id you were given
curl -s -b cookies.txt -H "Content-Type: application/json" -d '{"category": "entertainment", "mode": "voice"}' \
  $BASE/api/challenge/questions                          # a voice question, e.g. id 2382
curl -s -b cookies.txt -o question.wav $BASE/api/challenge/questions/2382/audio
curl -s -b cookies.txt -o option0.wav $BASE/api/challenge/questions/2382/options/0/audio
curl -s -b cookies.txt $BASE/api/challenge/leaderboard
```

`cookies.txt` holds your session.
