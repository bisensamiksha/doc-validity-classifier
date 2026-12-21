"""Constants used in more than one module. Define each value here and only here."""

DIT_MODEL_ID = "microsoft/dit-base-finetuned-rvlcdip"

# The incumbent check flags 21% of valid test documents. We match this rate to compare fairly.
INCUMBENT_FALSE_ALARM_RATE = 0.21

JPEG_QUALITY = 90  # quality of the re-save used for error level analysis
