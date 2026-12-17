"""Replace predict() with your model. Keep the session reset and public-action contract."""

from videolive.models.mmduet2 import CONTENT_PROMPT, native_action


class Adapter:
    def reset(self, prompt):
        # Discard all previous conversation and model state here, including any KV cache.
        self.prompt = prompt
        self.question = None
        self.frames = []

    def turn(self, paths, time_ms, public, question):
        if question is not None:
            self.question = question
        self.frames.extend(paths)
        reply = self.predict(time_ms, public, content_query=self.prompt == CONTENT_PROMPT)
        return native_action(reply, public)

    def predict(self, time_ms, public, *, content_query):
        """This toy sensor reports a word per frame. A real adapter receives JPEG paths."""
        visible = self.frames[-1] if self.frames else None
        if visible is not None and not isinstance(visible, str):
            raise NotImplementedError("Implement predict() for real JPEG frames. See the adapter README.")
        if not visible or (not content_query and visible == public):
            return "NO REPLY"
        return visible
