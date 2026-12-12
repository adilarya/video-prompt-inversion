import html
import re

# the regex patterns being used to filter out the data;
# carefully created after going through the prompts of the data (the labels to be predicted)
EMOJI_PATTERN = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
HTML_PATTERN = re.compile(
    r"</?\s*(?:a|b|i|u|s|em|strong|code|pre|span|div|p|br|li|ul|ol|h[1-6]|"
    r"blockquote|center|iframe|script|style|title|html|head|body|meta|"
    r"header|footer|main|aside)\b[^>]*>|<![^>]*>",
    re.IGNORECASE,
)
LORA_PATTERN = re.compile(r"<[\w-]+(?::[^<>:]*)?:-?\d+(?:\.\d+)?>")
BRACKET_PATTERN = re.compile(r"[<>]")

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
NEG_PATTERN = re.compile(r"(?:^|\s)--?neg\b.*?(?=\s--?[A-Za-z]+\b|$)", re.IGNORECASE | re.DOTALL)
CAMERA_PATTERN = re.compile(
    r"(?:^|\s)--?camera(?:\s+(?:zoom|pan|rotate|in|out|left|right|up|down|cw|ccw))*\b",
    re.IGNORECASE)
FLAG_PATTERN = re.compile(r"(?:^|\s)--?(?:ar|fps|gs|motion|w|v|seed|hide)\b(?:\s+[\d.:]+)?", re.IGNORECASE)
MOTION_PATTERN = re.compile(r"\bmotions?\s*\d+\b", re.IGNORECASE)
ATTACHMENT_PATTERN = re.compile(r"Message:\s*\d+\s*Attachments?", re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")

def clean_text(prompt) :
    if not isinstance(prompt, str) : # return nothing if the input isn't a string
        return ""

    clean_prompt = html.unescape(prompt) # converts named, decimal, and hexadecimal HTML character
    # references back into corresponding Unicode characters

    # getting rid of certain <> patterns
    # (1) emoji patterns, (2) html patterns, and (3) lora patterns

    # this is the first pass
    clean_prompt = EMOJI_PATTERN.sub(" ", clean_prompt)
    clean_prompt = HTML_PATTERN.sub(" ", clean_prompt)
    clean_prompt = LORA_PATTERN.sub(" ", clean_prompt)

    # the second pass unwraps the remaining <>
    clean_prompt = BRACKET_PATTERN.sub(" ", clean_prompt)

    # continuing to filter,
    clean_prompt = URL_PATTERN.sub(" ", clean_prompt) # getting rid of urls
    clean_prompt = NEG_PATTERN.sub(" ", clean_prompt) # getting rid of -neg string patterns
    clean_prompt = CAMERA_PATTERN.sub(" ", clean_prompt) # eliminating the camera information patterns
    clean_prompt = FLAG_PATTERN.sub(" ", clean_prompt) # eliminates flags
    clean_prompt = MOTION_PATTERN.sub(" ", clean_prompt)
    clean_prompt = ATTACHMENT_PATTERN.sub(" ", clean_prompt)

    clean_prompt = WHITESPACE_PATTERN.sub(" ", clean_prompt) # eliminating excess whitespace
    clean_prompt = clean_prompt.strip()

    return clean_prompt