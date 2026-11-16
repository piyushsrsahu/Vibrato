# Requirement Analysis

## 1. Stakeholders

| Stakeholder | Interest |
|---|---|
| Music student (primary user) | Practise alone and get objective feedback |
| Music teacher | Check a student's progress between lessons |
| Course supervisor | Evaluate the software process and product |

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR1 | The user can choose a single target note (C2-C6) and a hold duration. |
| FR2 | The user can choose a reference melody from a built-in library, transpose it and change its tempo. |
| FR3 | The app plays a synthesised version of the reference so the user can hear it first. |
| FR4 | The user can record singing in the browser or upload a WAV/MP3/OGG/FLAC file. |
| FR5 | The app estimates the sung pitch over time (pYIN) and converts it to note names and cents deviation. |
| FR6 | The app aligns the take to the reference with DTW so different tempos are tolerated. |
| FR7 | The app plots the sung pitch curve against the target pitch. |
| FR8 | The app reports % of notes in tune (within +/-50 cents), % of time in tune and mean absolute cents error, plus a per-note breakdown. |
| FR9 | An optional "ignore octave" mode scores a take sung an octave above/below the reference. |
| FR10 | The app classifies the singer's voice type (soprano/alto/tenor/bass) from pitch range and MFCC timbre features. |
| FR11 | The app rates the take's pitch stability as steady / wobbly / off-key. |
| FR12 | Every analysed take is saved to a local SQLite database. |
| FR13 | The user can view past sessions and a progress chart, and clear the history. |

## 3. Non-functional requirements

| ID | Requirement |
|---|---|
| NFR1 | Analysis of a 10 s take finishes in under 5 s on a laptop CPU. |
| NFR2 | Pitch estimates on clean tones are within 5 cents of the true pitch. |
| NFR3 | Runs offline after installation; no audio leaves the machine. |
| NFR4 | Setup is `pip install -r requirements.txt` and one `streamlit run` command. |
| NFR5 | Core logic is independent of the UI so it can be unit tested. |
| NFR6 | Unusable input (silence, very short clips) produces a clear message, not a crash. |

## 4. Actors

- **Student**: practises and reviews progress.
- **Teacher**: (secondary) reviews the history screen with the student.

## 5. Use cases

### UC1 - Practise a single note
- **Actor:** Student
- **Pre:** App is open.
- **Main flow:** 1. Student selects "Single note", picks a note and duration.
  2. Student plays the reference tone. 3. Student records the note.
  4. System tracks pitch, scores the take and shows chart + metrics.
  5. System saves the session.
- **Alternate:** 3a. Student uploads a file instead of recording.
- **Exception:** 4a. No voiced sound detected -> system asks the student to sing louder / closer to the mic.

### UC2 - Practise a melody
- **Actor:** Student
- **Main flow:** 1. Student selects a melody, optional transpose and tempo.
  2. Student listens to the reference. 3. Student records the phrase.
  4. System aligns the take with DTW, scores each note, shows the chart and
  per-note table. 5. System rates stability (steady/wobbly/off-key).
  6. System saves the session.
- **Alternate:** 1a. Student enables "ignore octave" when the melody is outside their range.

### UC3 - Find my voice type
- **Actor:** Student
- **Main flow:** 1. Student records a slow scale or glide from lowest to highest comfortable note.
  2. System reports detected range and predicted voice type with class probabilities.

### UC4 - Review progress
- **Actor:** Student / Teacher
- **Main flow:** 1. User opens the History tab. 2. System lists sessions and
  plots score over time per exercise.
- **Alternate:** 2a. User clears history after confirming.

### Use case diagram (text form)

```
            +-------------------------------------------+
            |                 Vibrato                   |
 Student ---|-- UC1 Practise single note                |
     |      |-- UC2 Practise melody ----<<include>>---- Score take (DTW)
     |      |-- UC3 Find voice type                     |
     +------|-- UC4 Review progress -------------------|--- Teacher
            +-------------------------------------------+
```

## 6. Constraints and assumptions

- Monophonic voice, reasonably quiet room.
- Browser must allow microphone access (Chrome/Firefox/Edge).
- Equal temperament with A4 = 440 Hz.
