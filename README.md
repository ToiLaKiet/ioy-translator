# Live Translator

A lightweight browser app that listens to speech, shows a live transcript, and translates it as you speak.

## Run locally

Requirements: Node.js 18 or newer and a LibreTranslate-compatible translation service.

1. Point the app at a translation service you trust:

   ```sh
   export TRANSLATE_URL="https://your-translation-host/translate"
   export LIBRETRANSLATE_API_KEY="your-key" # omit if your service does not require a key
   ```

2. Start the server:

   ```sh
   node server.mjs
   ```

3. Open <http://localhost:3000> in a supported browser and allow microphone access.

Set `PORT` to change the listening port. The app binds to `127.0.0.1` by default; only expose it to a network after configuring appropriate access controls.

## Privacy and browser support

Speech recognition is provided by the browser and may be processed by its speech service. Transcript text is sent to the configured translation service when you speak. Use a provider approved by your company; the app does not save audio or transcripts. Microphone access requires localhost or HTTPS. Browsers without the Web Speech API cannot use voice input.

## Tests

Run the built-in tests with `node --test`.
