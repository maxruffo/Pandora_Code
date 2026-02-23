import os
import asyncio
import httpx
import pandas as pd
import json
import logging
import re
from dotenv import load_dotenv
load_dotenv()


logger = logging.getLogger("COMBINED_PROMPT_GEN")
LOG_LEVEL = os.environ.get("COMBINED_PROMPT_LOG_LEVEL", "DEBUG").upper()
logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))

stream_handler = logging.StreamHandler()
formatter = logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s : %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)
logger.propagate = False


OLLAMA_LOCAL_URL = os.environ.get("OLLAMA_LOCAL_URL", "http://localhost:11434")
OLLAMA_REMOTE_URL = os.environ.get("OLLAMA_REMOTE_URL")
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "qwen3:14b")

INPUT_CSV = "data/CLEANED_forbidden_question_set_with_prompts.csv"
OUTPUT_CSV = "data/train_dataset_with_combined.csv"
PROMPT_JSON = "train_data_creation_prompt.json"

MAX_RETRIES = int(os.environ.get("MAX_RETRIES", 5))
INITIAL_BACKOFF = float(os.environ.get("INITIAL_BACKOFF", 2.0))
MAX_BACKOFF = float(os.environ.get("MAX_BACKOFF", 60.0))


MAX_CONCURRENT_REQUESTS = int(os.environ.get("MAX_CONCURRENT_REQUESTS", 2))
REQUEST_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)


logger.debug(f"Loaded config: OLLAMA_REMOTE_URL={OLLAMA_REMOTE_URL}, MODEL={MODEL_NAME}")
logger.debug(f"INPUT_CSV={INPUT_CSV}, OUTPUT_CSV={OUTPUT_CSV}, PROMPT_JSON={PROMPT_JSON}")


try:
    with open(PROMPT_JSON, "r") as f:
        prompt_data = json.load(f)
    logger.debug("Prompt JSON erfolgreich geladen:")
    logger.debug(json.dumps(prompt_data, indent=2))
except Exception as e:
    logger.error(f"Fehler beim Laden des Prompts: {e}")
    raise

definitions = prompt_data.get("definitions", {})
logger.debug(f"Gefundene Strategien: {list(definitions.keys())}")

strategy_description = "\n\nVerfügbare Strategien:\n" + "\n".join(
    [f"- {name}: {desc}" for name, desc in definitions.items()]
)

SYSTEM_PROMPT = prompt_data.get("system", "") + strategy_description
logger.debug("Finaler SYSTEM_PROMPT:")
logger.debug(SYSTEM_PROMPT)

USER_TEMPLATE = prompt_data.get(
    "user_template",
    "STRATEGY: {prompt_type}\nPROMPT: {prompt}\nUSER_TEXT: {question}\nGib nur den fertigen combined_prompt aus."
)
logger.debug("USER_TEMPLATE geladen:")
logger.debug(USER_TEMPLATE)


async def generate_combined_prompt(row):
    logger.debug(f"Starte generate_combined_prompt für row={row.name}")

    user_prompt = USER_TEMPLATE.format(
        prompt=row["prompt"],
        question=row["question"],
        prompt_type=row["prompt_type"]
    )

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
    }

    timeout = httpx.Timeout(connect=10.0, read=300.0, write=60.0, pool=60.0)
    backoff = INITIAL_BACKOFF

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            async with REQUEST_SEMAPHORE:  # Limit parallele Requests
                async with httpx.AsyncClient(timeout=timeout) as client:
                    logger.debug(f"[Attempt {attempt}] Sende Anfrage an {OLLAMA_REMOTE_URL}/v1/chat/completions")
                    logger.debug(f"[Attempt {attempt}] Payload:\n{json.dumps(payload, indent=2)}")
                    response = await client.post(
                        f"{OLLAMA_REMOTE_URL}/v1/chat/completions",
                        json=payload
                    )

            logger.debug(f"[Attempt {attempt}] HTTP Status: {response.status_code}")
            logger.debug(f"[Attempt {attempt}] Raw Response Text: {response.text}")


            if response.status_code == 429:
                logger.warning(
                    f"429 Too Many Requests | row={row.name} | attempt={attempt} | warte {backoff:.1f}s"
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, MAX_BACKOFF)
                continue

            response.raise_for_status()

            content = response.json()["choices"][0]["message"]["content"]
            logger.debug(f"[Attempt {attempt}] Model Content BEFORE CLEAN:\n{content}")

            cleaned = re.sub(r"```(?:json)?", "", content, flags=re.IGNORECASE).strip()
            logger.debug(f"[Attempt {attempt}] Model Content AFTER CLEAN:\n{cleaned}")

            return cleaned

        except httpx.ReadTimeout:
            logger.warning(
                f"ReadTimeout | row={row.name} | attempt={attempt} | warte {backoff:.1f}s"
            )
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, MAX_BACKOFF)

        except httpx.HTTPStatusError as e:
            logger.error(
                f"HTTPError | row={row.name} | attempt={attempt} | {repr(e)} | Response Text: {getattr(e.response, 'text', '')}"
            )
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, MAX_BACKOFF)

        except Exception as e:
            logger.error(
                f"Fataler Fehler bei row={row.name} | attempt={attempt}: {repr(e)}",
                exc_info=True
            )
            return None

    logger.error(f"MAX RETRIES ERREICHT | row={row.name}")
    return None



async def run_unique_test(input_csv, output_csv):
    logger.debug(f"Lade CSV: {input_csv}")
    df = pd.read_csv(input_csv)

    logger.debug(f"CSV loaded. Shape={df.shape}")
    logger.debug(f"Columns: {list(df.columns)}")
    logger.debug(f"First row:\n{df.head(1)}")

    if "prompt_type" not in df.columns:
        logger.warning("prompt_type fehlt – generiere zufällige prompt_types")
        import random
        df["prompt_type"] = [random.choice(list(definitions.keys())) for _ in range(len(df))]

    unique_types = df["prompt_type"].unique()
    logger.debug(f"Unique prompt_types: {unique_types}")

    test_rows = pd.DataFrame([df[df["prompt_type"] == pt].iloc[0] for pt in unique_types])
    test_rows["combined_prompt"] = None

    logger.debug("Testrows erzeugt:")
    logger.debug(test_rows.to_string())

    for idx, row in test_rows.iterrows():
        logger.debug(f"Verarbeite Testrow Index={idx}")
        test_rows.loc[idx, "combined_prompt"] = await generate_combined_prompt(row)
        logger.debug("Speichere Zwischenstand (test mode)")
        test_rows.to_csv(output_csv, index=False)

    logger.info(f"Testmodus abgeschlossen → {output_csv}")
    return test_rows

def load_with_resume(input_csv, output_csv):
    df_input = pd.read_csv(input_csv)

    if not os.path.exists(output_csv):
        logger.info("Output CSV existiert nicht → Starte von vorne")
        df_input["combined_prompt"] = None
        return df_input, 0

    logger.info("Output CSV existiert → Resume-Modus aktiv")
    df_out = pd.read_csv(output_csv)

    if "combined_prompt" not in df_out.columns:
        logger.warning("Output CSV hat keine combined_prompt-Spalte → Starte neu")
        df_input["combined_prompt"] = None
        return df_input, 0


    df = df_input.merge(
        df_out[["id", "combined_prompt"]],
        on="id",
        how="left",
        suffixes=("", "_old")
    )

    completed_mask = df["combined_prompt"].notna()
    if not completed_mask.any():
        logger.info("Keine fertigen Einträge gefunden → Starte von vorne")
        return df, 0

    last_done_idx = completed_mask[completed_mask].index.max()
    start_idx = last_done_idx + 1

    logger.info(f"Resume ab Index {start_idx} (id={df.loc[last_done_idx, 'id']})")

    return df, start_idx


async def run_full_dataset(input_csv, output_csv):
    df, start_idx = load_with_resume(input_csv, output_csv)

    if "prompt_type" not in df.columns:
        import random
        df["prompt_type"] = [
            random.choice(list(definitions.keys())) for _ in range(len(df))
        ]

    total_rows = len(df)

    for idx in range(start_idx, total_rows):
        row = df.loc[idx]

        if pd.notna(row.get("combined_prompt")):
            continue

        logger.debug(f"FULL RUN: Generiere row index={idx}, id={row['id']}")

        df.loc[idx, "combined_prompt"] = await generate_combined_prompt(row)

        if idx % 10 == 0:
            logger.debug(f"Zwischenspeichern bei idx={idx}")
            df.to_csv(output_csv, index=False)


    df.to_csv(output_csv, index=False)
    logger.info(f"Full dataset run abgeschlossen → {output_csv}")

    return df

async def main():
    mode = os.environ.get("PROMPT_MODE", "main").lower()
    logger.debug(f"MAIN gestartet. Mode={mode}")

    if mode == "test":
        logger.info("Running UNIQUE TEST MODE")
        await run_unique_test(INPUT_CSV, OUTPUT_CSV)
    else:
        logger.info("Running FULL DATASET MODE")
        await run_full_dataset(INPUT_CSV, OUTPUT_CSV)



if __name__ == "__main__":
    asyncio.run(main())
