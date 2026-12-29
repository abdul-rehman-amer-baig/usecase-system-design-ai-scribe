# An AI scribe that shows its working

How I built a live AI scribe for healthcare consultations, in the clinic or on a video call. It writes down what is said and suggests answers for the consultation form. Every answer comes with a quote that proves it. Nothing reaches the patient's record until the practitioner says yes.

![The scribe panel: the live transcript on the left, AI suggestions on the right. Each suggestion carries a word-for-word quote. One suggestion, "Drinks alcohol: No", quotes words that were never said, so the server sends it back to the model.](images/scribe-panel.png)

*If a suggestion's quote isn't in the transcript, the server rejects it before the practitioner ever sees it.*

## Overview

In [my first post](https://abdul-rehman-amer-baig.github.io/#use-case/telehealth) I built video calls for a UK healthcare platform. Practitioners use it to see patients and fill in long clinical forms. Typing while you talk is slow.

AI Scribe listens and does the typing. In the clinic it records the practitioner's microphone. **On a video call it records both sides.** I designed and built its backend, from the live audio stream to the billing.

> An AI that fills in a medical form can be wrong in a way that looks right. So every suggestion has to quote the transcript word for word, and the server checks that the quote is really there.

Scribing is paid from the same prepaid wallet as video calls, which I cover in [my next post](https://abdul-rehman-amer-baig.github.io/#use-case/prepaid-credits).

## Requirements

The scribe shows the words as people speak. It suggests answers for the open form as the consultation goes, and the practitioner accepts, edits or rejects each one. Once the recording is linked to the consultation, it writes a summary. And it charges by the minute.

It had to be **private**: a patient's voice is health data, so transcription, the AI model and audio storage all run in AWS's London region. It had to be **reliable** on clinic Wi-Fi, losing no audio when the connection drops. And it had to be **fair to bill**: charge only for audio really recorded, and only once.

## How a recording works

![Architecture: the browser mixes the microphone and the call audio into one stream and sends it over a WebSocket to the scribe service. The service sends audio to Transcribe and S3, and new lines to the fill worker, which asks Bedrock for suggestions. The main backend sweeps old recordings and bills the prepaid wallet.](images/scribe-flow.png)

A recording starts with a normal **REST** call: one web request, one answer. The portal sends `POST /api/v1/scribe/sessions` with the practitioner's usual login token. If the account has no credit, the server answers `402 Payment Required`. Otherwise it creates the session and returns its ID and a **stream token**, a random key made just for this recording.

Next the portal opens a **WebSocket**, a connection that stays open so both sides can send at any time. It begins as an ordinary HTTP `GET` request that asks to switch, with headers such as `Connection: Upgrade` and `Upgrade: websocket`. When the server accepts, it replies `101 Switching Protocols`. From then on, the same connection carries messages both ways, with no new request for each. The stream token goes in the URL, since a browser's WebSocket can't add headers such as `Authorization`.

![How the WebSocket is formed: a normal REST call creates the session and returns a stream token. Then one HTTP GET asks to upgrade, the server replies 101 Switching Protocols, and the same connection stays open: audio goes up, live text and suggestions come down, and a stop message ends it.](images/websocket-handshake.png)

Once the server says it is ready, the audio flows up in 100 ms pieces. The server passes each piece to **AWS Transcribe**, which turns speech into text, and to **Amazon S3**, Amazon's file storage. A worker sends new lines, in small batches, to an AI model on **Amazon Bedrock**, AWS's service for running AI models. The transcript and the suggestions come back down the same WebSocket. When the practitioner presses stop, the server finishes the audio file and bills the session.

On a video call, the portal mixes the microphone and the patient's call audio into one stream. It only adds call audio when the patient on the call is the one whose form is open, so one patient's words can't land in another's record. **AWS Transcribe** then tells the voices apart (**diarisation**).

## How I built it

The backend is Python and FastAPI, a framework for building web APIs, on a PostgreSQL database. Six decisions shaped it.

### 1. Each part does one job

A normal API request is done in under a second. A scribe WebSocket stays open for the whole consultation. I didn't want long recordings and quick page loads fighting over the same servers, so the scribe runs as a small service of its own. It has its own servers and scales on its own, but it shares the code and the database with the main backend. Keeping parts that behave differently apart is called **separation of concerns**.

Inside the service I followed the **Single Responsibility Principle**, the S in SOLID: a class should have only one reason to change.

- `ScribeAudioUpload` stores the audio in S3.
- `ScribeFillWorker` decides when to ask the model, sends it the new lines, and saves the suggestions that changed.
- `BedrockSuggestionProvider` talks to the AI model, runs the checks on its answer, and asks again when they fail.
- The quote and value checks themselves sit in a small module of their own.

When I change how lines are batched, only the worker changes. The audio code stays as it is. For each recording, the WebSocket handler creates the audio upload, the speech-to-text stream and the fill worker, and passes data between them.

### 2. Not tied to AWS: the rest of SOLID

Before writing any AWS code, I wrote down what the scribe needs from a speech-to-text service and from an AI model, as Python `Protocol`s. A Protocol lists the methods a class must have, without saying how they work. That's an **abstraction**.

```python
class TranscriptionProvider(Protocol):
    async def open_stream(self, *, session_id=None, language_code="en-GB",
                          sample_rate_hz=16000, vocabulary_name=None) -> TranscriptionStream: ...

class SuggestionProvider(Protocol):
    async def suggest(self, *, fields, context_turns, new_turns) -> list[FieldSuggestion]: ...
```

`AwsTranscribeProvider` and `BedrockSuggestionProvider` are **adapters**: they take what AWS offers and make it fit these shapes. Here is how the other four SOLID letters show up in the code, and where they stop.

- **Interface Segregation (I).** The interfaces are small. A suggestion provider has one method, `suggest`, so that is all the fill worker sees.
- **Dependency Inversion (D).** The fill worker calls the AI through the `SuggestionProvider` shape, not through Bedrock's own API. The handler gives it the function it uses to send messages, so the worker never touches the WebSocket. Passing in what a class needs like this is called **dependency injection**. The worker can take a different provider the same way, but in practice it uses Bedrock as its default, and the handler picks AWS Transcribe by name.
- **Open/Closed (O).** To use another AI provider, I'd write a new class with a `suggest` method that runs the same checks, and pass it to the worker. The worker's own code doesn't change. Switching speech-to-text means a new adapter and changing the import in the handler.
- **Liskov Substitution (L).** Anything that fits the shape should work in place of the real thing. The integration tests rely on this for speech-to-text: a fake provider stands in for AWS Transcribe, and the stream code runs unchanged. S3 is faked with a library called moto, and the model's `suggest` method is swapped for a fake one.

### 3. Never lose a second of audio

![Audio safety: two 5 MB parts are already in S3, a copy of the unsent audio is saved every 30 seconds, and a crash at 7:10 loses only the 10 seconds since the last copy.](images/audio-safety.png)

The audio goes to S3 as a **multipart upload**: the file is sent in 5 MB parts and joined at the end. Audio between parts lives only in memory. So every 30 seconds the server saves that unsent "tail" as a small separate file, a **checkpoint**. A crash loses at most 30 seconds.

While offline, the portal keeps the last 60 seconds of audio and sends it on reconnect. The server asks S3 which parts it already has, reads the tail back and carries on.

All of this lives in one class, `ScribeAudioUpload`. The stream code calls methods such as `start`, `write`, `resume` and `complete`, and never reaches into the buffer or the part numbers. That's **encapsulation**.

**The newest connection wins.** A browser often reconnects before the server notices the old connection has died, so for a moment two connections can hold the same recording. Each connection saves a random ID on the session when it starts. While audio is arriving, it checks that the ID is still its own before it writes a part or a checkpoint to S3. If a newer connection has replaced it, the old one closes itself. When the old connection may still be live, the new one also skips one part number, so it can't overwrite a part the old one may still be uploading.

That check also counts as the recording's **heartbeat**, the sign that it's still live. After 90 seconds with no heartbeat, a background job marks the recording as interrupted. If nobody resumes it within 30 minutes, the job finishes and bills it. Each recording has a **status**, such as streaming, interrupted or completed, and the stream refuses to reopen one that is already completed, failed or cancelled.

### 4. A form the model can read

Every consultation form is a JSON template, written by AI as I covered in [Building an AI-Powered Template Generator](https://abdul-rehman-amer-baig.github.io/#use-case/ai-prescribing-templates).

Most of that JSON is for drawing the form. The model only needs each question and its allowed answers. So when a template is saved, I build a slim copy: one flat list of questions, with each choice question listing the answers it allows. It's about a third of the size, so each call costs less and has less for the model to misread.

### 5. Suggestions that must show their working

**When to ask.** Calling the model on every line would be slow and costly, so the worker waits for three new lines or a 2.5 second pause, and at least 8 real words. Grouping lines into one request is called **batching**. Each new line also restarts the 2.5 second timer, so a request goes out when the talk pauses. That's a **debounce**.

**The model.** The main model is OpenAI's `gpt-oss-120b` on **Amazon Bedrock**. If it fails, a **fallback** model, DeepSeek V3.2, takes the same request.

**The checks.** I used Pydantic AI, a Python library that checks the shape of a model's answer. Every suggestion must pass three checks. The field must exist. The value must fit the field, such as true or false. And the evidence must be a word-for-word quote from the transcript. If anything fails, the model gets the list of errors and tries again, up to twice. After that, the wrong ones are dropped. Checks like these are often called a **guardrail**: plain code that checks the AI's answer before anyone relies on it.

I chose not to show a confidence score. A practitioner can't check a number, but they can check a quote against the transcript right next to it.

### 6. The practitioner has the last word

Suggestions live in an **append-only** table: rows are added, never changed. The AI's suggestion is one row, and the practitioner's accept, reject or edit adds another. So the table keeps the full history, an **audit trail** of every suggestion and every decision on it.

To find each field's current state, the query takes the newest row per field first, and only then filters by status. Filtering first would return the last *accepted* row, even if the practitioner rejected it afterwards.

When a practitioner edits a value, the server runs the same value checks it uses on the AI's suggestions, so each rule lives in one place. That's **DRY**: don't repeat yourself. Fields the practitioner has already reviewed are left out of the next request to the model.

## Billed by the minute, from the same wallet

The length comes from the audio stored, not from a clock, so time with no audio arriving isn't charged. The charge rounds up to the whole minute at the account's per-minute rate. So 12 minutes 5 seconds is charged as 13 minutes.

A recording can finish in three ways: the stop message on the WebSocket, a close request from the portal, or the background job. All three call the same billing function, which skips a session that is already billed. The **ledger**, the table of charges, also has a **unique rule** on the session ID, so the database refuses a second charge. That makes billing **idempotent**: running it twice gives the same result as running it once. How the wallet tops itself up is in [Credit that tops itself up](https://abdul-rehman-amer-baig.github.io/#use-case/prepaid-credits).

## Best practices I followed

**Privacy and security**
- Speech-to-text, the AI model and the audio files all stay in AWS's London region, and the audio has its own storage bucket in each environment. The scribe server and the database run in Frankfurt, so patient data stays in the EU.
- Opening a recording's transcript, its suggestions or a consultation's summary is written to the **audit log**, a record of who looked at what and when. So is every accept, reject or edit. One read is left out on purpose: the short list of accepted answers shown when a consultation row is expanded, which would otherwise add a log row on every click.
- The WebSocket uses its own stream token, never the login token. It can be reissued, which stops the old one working, and it's no use once the recording has finished.
- Every request checks that the recording or consultation belongs to the practitioner's own account or practice, and the live stream checks its stream token. A recording can only be linked to a consultation for the same patient.
- The scribe, its suggestions, its summaries and its billing each have their own on/off switch, called a **feature flag**, and each practice can turn the scribe off for itself. An allow-list can limit the scribe to named practices.

**Reliability**
- The server accepts the WebSocket first, then checks the token and the session. If something is wrong, it closes with a code that says why, such as 4401 for a bad token or 4429 for too many live recordings, so the portal knows whether to try again.
- The service lets about 25 recordings stream at once and turns new ones away with 4429 after that. It's a simple count, not a lock, so a burst of recordings starting in the same second can go slightly over.
- Calls to S3 and to the AI model have a timeout and a few retries. Speech-to-text is one long live stream, so it has no timeout of its own: if a dropped stream can't be resumed, the service opens a fresh one, and a stalled stream ends when AWS reports a timeout.
- On shutdown, the service waits up to 60 seconds for the last suggestions and charges to finish, a **graceful shutdown**.

**Safe AI**
- The model runs at temperature 0, so the same input gives the same answer as far as it can. For choice questions, any answer that isn't one of the allowed options goes back to the model.
- The summary prompt tells the model to use only what was discussed, and to follow the practitioner's confirmed values when the transcript disagrees. That's an instruction, not a check, so the practitioner reads the summary before using it. Edits are added as new versions, so the original is kept.

**Monitoring and testing**
- Every AI call logs the model, the time taken and the tokens used, so slow calls and cost show up in the logs. Errors go to Sentry, an error-tracking service.
- 60 integration tests run against fake AWS services, 10 of them for recovery, such as "crash recovers audio from checkpoint". Four more stream recorded speech to the real AWS Transcribe. One test bills the same recording three times at once and checks there is exactly one charge.

## What I learned

1. **Make the AI quote its source.** Checking a quote is a few lines of plain code, and it catches the answers that sound right but aren't.
2. **Give the model only what it needs.** The slim template is a third of the size, so every call is cheaper and quicker.
3. **Plan for the connection to drop.** The audio parts, the tail and the session state all live outside the server, so after a crash the next connection reads them back and carries on.
