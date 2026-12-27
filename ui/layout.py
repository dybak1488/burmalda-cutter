"""Gradio layout and event wiring for BurmaldaCutter.

``build_demo(app_module)`` receives the running ``app`` module (so every handler
and constant stays defined in ``app.py``) and assembles the Blocks UI, returning
the ``demo`` object. Keeping the callbacks on ``app`` preserves the module-level
``app.demo`` contract used by the UI tests.
"""


def build_demo(app_module):
    a = app_module
    gr = a.gr

    with gr.Blocks(title="🎬 BurmaldaCutter — нарезка клипов") as demo:
        gr.Markdown(
            """
            # 🎬 BurmaldaCutter
            Длинный стрим → вертикальные клипы с AI-субтитрами. Студийный пайплайн: Whisper, LLM-отбор и FFmpeg в одном окне.
            <div class="studio-badges">
            <span class="studio-badge">🎙 Whisper</span>
            <span class="studio-badge">🧠 LLM</span>
            <span class="studio-badge">🎞 FFmpeg</span>
            <a class="studio-badge" href="/landing" target="_blank" rel="noopener">🌐 Лендинг</a>
            </div>
            """,
            elem_classes=["studio-header"]
        )
        with gr.Row():
            with gr.Column(scale=1, elem_classes=["left-panel"]):
                face_ok = a.face_detection_available()

                # Presets sit above the tabs: switching a whole set is a one-click action,
                # while every individual knob stays visible inside its own tab.
                with gr.Group(elem_classes=["preset-panel"]):
                    with gr.Row():
                        preset_dropdown = gr.Dropdown(
                            choices=a.preset_choices(),
                            value=None,
                            label="Пресет настроек",
                            info="Кадр, вебка и субтитры",
                            scale=3
                        )
                        preset_name_input = gr.Textbox(
                            value="",
                            label="Имя пресета",
                            placeholder="например: CS2 — вебка слева",
                            scale=2
                        )
                    with gr.Row():
                        preset_save_btn = gr.Button("💾 Сохранить", size="sm", scale=1)
                        preset_delete_btn = gr.Button("🗑 Удалить", size="sm", scale=1, variant="stop")
                        builtin_dropdown = gr.Dropdown(
                            choices=list(a.BUILTIN_LAYOUTS), value=None,
                            label="Готовый профиль оформления", scale=3)
                        builtin_apply = gr.Button("Применить профиль", size="sm", scale=1)
                    with gr.Row():
                        preset_confirm = gr.Checkbox(
                            value=False, label="Подтверждаю перезапись / удаление пресета", scale=3)
                        preset_status = gr.Markdown("", elem_classes=["preset-status"], scale=2)

                with gr.Tabs():
                    # ------------------------------------------------------------------
                    # 1. Source and cutting
                    # ------------------------------------------------------------------
                    with gr.Tab("⚡ Источник и нарезка"):
                        with gr.Group(elem_classes=["sub-card"]):
                            gr.Markdown("🎬 Исходное видео", elem_classes=["panel-title"])
                            video_input = gr.File(
                                file_count="single",
                                file_types=[".mp4", ".mkv", ".mov", ".webm", ".m4v", ".avi", ".mpg", ".mpeg", ".ts"],
                                type="filepath",
                                label="Загрузите видео (MP4 / MKV / MOV)",
                                interactive=True
                            )
                            local_path_input = gr.Textbox(
                                value="",
                                label="…или полный путь к файлу на диске",
                                placeholder=r"C:\Video\запись.mp4",
                                info="Для больших файлов надёжнее и быстрее: без копирования через браузер и без блокировок в Temp"
                            )
                        with gr.Group(elem_classes=["sub-card", "url-card"]):
                            gr.Markdown("🔗 Загрузка по ссылке", elem_classes=["panel-title"])
                            url_input = gr.Textbox(
                                label="Или ссылка на видео / VOD стрима (YouTube, Twitch, Kick)",
                                placeholder="https://www.youtube.com/watch?v=...",
                                info="yt-dlp скачает ролик в папку downloads и подставит путь ниже"
                            )
                            with gr.Row():
                                url_quality = gr.Dropdown(
                                    choices=["1080p", "720p"],
                                    value="1080p",
                                    filterable=False,
                                    scale=1,
                                    label="Качество"
                                )
                                url_download_btn = gr.Button("⬇️ Скачать", size="sm", scale=1)
                            url_status = gr.Markdown("", elem_classes=["preset-status"])
                        with gr.Group(elem_classes=["sub-card"]):
                            gr.Markdown("🎯 Отбор моментов", elem_classes=["panel-title"])
                            content_profile = gr.Dropdown(
                                choices=list(a.CONTENT_PROFILE_LABELS),
                                value=a.PROFILES[a.DEFAULT_PROFILE]["label"],
                                filterable=False,
                                label="Профиль контента",
                                info="Авто определяет тип контента и вес экшена по расшифровке; "
                                     "профиль меняет отбор и критерии LLM, не геометрию или границы клипа"
                            )
                            with gr.Row():
                                target_length = gr.Slider(
                                    minimum=20,
                                    maximum=60,
                                    value=40,
                                    step=5,
                                    label="Желаемая длина клипа (сек)",
                                    info="Длина нарезанных отрезков"
                                )
                                juicy_threshold = gr.Slider(
                                    minimum=50,
                                    maximum=95,
                                    value=75,
                                    step=1,
                                    label="Порог сочности (Score min threshold)",
                                    info="Минимальный балл включительно: математика или LLM; шкалы отличаются"
                                )
                            max_clips = gr.Number(
                                value=0,
                                precision=0,
                                label="Максимум клипов (0 = без ограничений)",
                                info="Лимит количества клипов"
                            )
                            with gr.Row():
                                range_start_input = gr.Textbox(
                                    value="",
                                    label="Начало интервала (сек или MM:SS)",
                                    placeholder="0 или 01:20",
                                    info="Необязательно"
                                )
                                range_end_input = gr.Textbox(
                                    value="",
                                    label="Конец интервала (сек или MM:SS)",
                                    placeholder="600 или 15:00",
                                    info="Необязательно"
                                )
                            whisper_language = gr.Dropdown(
                                choices=list(a.WHISPER_LANGUAGE_CHOICES.keys()),
                                value=a.DEFAULT_WHISPER_LANGUAGE,
                                filterable=False,
                                label="Язык распознавания Whisper",
                                info=("ru — русская речь, автоопределение — игры и микс языков, "
                                      "en — английская речь")
                            )
                        with gr.Group(elem_classes=["sub-card"]):
                            gr.Markdown("🎬 Перед рендером", elem_classes=["panel-title"])
                            review_enabled = gr.Checkbox(
                                value=False,
                                label="Ревью кандидатов перед рендером",
                                info="После отбора пайплайн остановится до FFmpeg: вы выберете клипы сами"
                            )

                    # ------------------------------------------------------------------
                    # 2. Frame, retention panel and midroll
                    # ------------------------------------------------------------------
                    with gr.Tab("🎨 Кадр, залипалка и мидролл"):
                        with gr.Group(elem_classes=["sub-card"]):
                            gr.Markdown("🖼 Формат и кроп", elem_classes=["panel-title"])
                            with gr.Row():
                                clip_format = gr.Dropdown(
                                    choices=["9:16", "4:5", "1:1", "16:9"],
                                    value="9:16",
                                    filterable=False,
                                    label="Формат клипа",
                                    info="1:1 и 16:9 всегда без вебки сверху"
                                )
                                crop_offset = gr.Dropdown(
                                    choices=["Авто-трекинг", "Центр", "Левее", "Правее"],
                                    value="Авто-трекинг",
                                    filterable=False,
                                    label="Позиция обрезки (Crop Offset)",
                                    info="Смещение или авто-трекинг"
                                )
                            layout_mode = gr.Dropdown(
                                choices=[a.LAYOUT_PLAIN, a.LAYOUT_WEBCAM_TOP,
                                         a.LAYOUT_WEBCAM_SQUARE_BLUR, a.LAYOUT_CENTER_16_9_BLUR,
                                         a.LAYOUT_RETENTION_RINGS,
                                         a.LAYOUT_WEBCAM_RETENTION_RINGS],
                                value=a.LAYOUT_PLAIN,
                                filterable=False,
                                label="Режим компоновки кадра",
                                info=("«1:1 (блюр)» — вебка и квадрат игры; "
                                      "«16:9 по центру (блюр)» — весь кадр игры "
                                      "с размытым фоном; «залипалка» — игра или "
                                      "вебка сверху, залипалка снизу (9:16 и 4:5)")
                            )
                            retention_style = gr.Dropdown(
                                choices=list(a.RETENTION_STYLES.values()) + [a.RETENTION_BG_STYLE],
                                value=a.PRESET_FALLBACKS["retention_style"],
                                filterable=False,
                                label="Стиль залипалки",
                                info=("Используется режимами «Кадр + залипалка» и «Вебка + залипалка»: "
                                      "кольца, тоннель-пожиратель, счётчик отскоков, чаша дуг с "
                                      "множителями или случайное видео из папки retention_bg/")
                            )
                            webcam_pos = gr.Dropdown(
                                choices=["Верхний левый угол", "Верхний правый угол", "Нижний левый угол",
                                         "Нижний правый угол", "По центру слева", "По центру справа"],
                                value="Верхний левый угол",
                                filterable=False,
                                label="Позиция веб-камеры в исходнике",
                                info="Угол или центральная зона (треть экрана) — откуда вырезать вебку"
                            )
                        with gr.Group(elem_classes=["sub-card"]):
                            gr.Markdown("🎥 Геометрия веб-камеры", elem_classes=["panel-title"])
                            webcam_height_pct = gr.Slider(
                                minimum=20,
                                maximum=40,
                                value=30,
                                step=5,
                                label="Высота веб-камеры (%)",
                                info="Доля высоты итогового видео"
                            )
                            # full-width rows: sliders squeezed into half-columns break their captions
                            webcam_zoom = gr.Slider(
                                minimum=1.0,
                                maximum=2.2,
                                value=1.35,
                                step=0.05,
                                label="Зум веб-камеры",
                                info="Больше — плотнее рамка вокруг лица"
                            )
                            webcam_face_center = gr.Checkbox(
                                value=False,
                                label="Автоцентр вебки по лицу",
                                info=("YuNet-детектор OpenCV сам наводит рамку на стримера" if face_ok
                                      else "OpenCV не найден — автоцентр недоступен")
                            )
                            webcam_offset_x = gr.Slider(
                                minimum=0,
                                maximum=100,
                                value=0,
                                step=1,
                                label="Смещение вебки по X (%)",
                                info=("Двигает рамку по всей ширине кадра: 0 — у края выбранного угла, "
                                      "100 — у противоположного; при автоцентре 0 — точно по лицу")
                            )
                            webcam_offset_y = gr.Slider(
                                minimum=0,
                                maximum=100,
                                value=0,
                                step=1,
                                label="Смещение вебки по Y (%)",
                                info=("Двигает рамку по всей высоте кадра от края выбранного угла "
                                      "к противоположному; для «центра» 0 — посередине, 100 — у нижнего "
                                      "края; при автоцентре 0 — точно по лицу")
                            )
                            uniquify = gr.Checkbox(
                                value=False,
                                label="Умная уникализация клипов",
                                info=("Каждый клип получает свой незаметный зум, скорость, цвет и шум — "
                                      "повторные загрузки не совпадают побайтово")
                            )
                        with gr.Group(elem_classes=["sub-card"]):
                            gr.Markdown("📢 Партнёрский мидролл (вставка в середину)",
                                        elem_classes=["panel-title"])
                            midroll_enabled = gr.Checkbox(
                                value=False,
                                label="Вставлять видео-мидролл в середину клипа",
                                info=("Вставляет интеграцию в середину клипа (до 40-й сек) "
                                      "с паузой основного ролика, без ускорения и искажений")
                            )
                            midroll_path = gr.Textbox(
                                value="",
                                label="Путь к файлу интеграции (.mp4/.mov)",
                                placeholder=r"C:\Video\midroll.mp4",
                                info=("Вставляет интеграцию в середину клипа (до 40-й сек) "
                                      "с паузой основного ролика, без ускорения и искажений")
                            )
                        with gr.Group(elem_classes=["sub-card"]):
                            gr.Markdown("👁 Контроль кадра", elem_classes=["panel-title"])
                            with gr.Row():
                                preview_seconds = gr.Number(
                                    value=0,
                                    precision=1,
                                    label="Секунда кадра (0 = 25 % ролика)",
                                    info="Точка, по которой проверяется рамка",
                                    scale=2
                                )
                                preview_btn = gr.Button("👁 Проверить кадр", size="sm", scale=1)
                            preview_image = gr.Image(
                                label="Предпросмотр рамки вебки",
                                interactive=False,
                                height=260
                            )
                            preview_composition = gr.Image(label="Предпросмотр итоговой композиции",
                                                           interactive=False, height=320)
                            preview_state = gr.State(value=None)
                            preview_status = gr.Markdown(
                                "Стоп-кадр загружается кнопкой; рамки обновляются без декодирования видео.",
                                elem_classes=["preset-status"])

                    # ------------------------------------------------------------------
                    # 3. Subtitles and Telegram
                    # ------------------------------------------------------------------
                    with gr.Tab("💬 Субтитры и Telegram"):
                        with gr.Group(elem_classes=["sub-card"]):
                            gr.Markdown("💬 Субтитры и распознавание", elem_classes=["panel-title"])
                            with gr.Row():
                                subtitle_style = gr.Dropdown(
                                    choices=list(a.SUBTITLE_PRESETS.keys()),
                                    value=a.DEFAULT_SUBTITLE_STYLE,
                                    filterable=False,
                                    label="Стиль субтитров",
                                    info="Акцентное слово подсвечивается и «подпрыгивает»"
                                )
                                subtitle_font_size = gr.Slider(
                                    minimum=40,
                                    maximum=110,
                                    value=68,
                                    step=2,
                                    label="Размер шрифта субтитров",
                                    info="Пиксели при ширине 1080"
                                )
                            margin_v = gr.Number(
                                value=420,
                                label="Отступ субтитров снизу MarginV (px)",
                                info="Оставляет чистое место под баннеры"
                            )
                            dictionary_text = gr.Textbox(
                                value="",
                                lines=4,
                                label="Словарь замен для субтитров",
                                placeholder=a.EXAMPLE_DICTIONARY,
                                info=("По строке «ошибка -> исправление». Меняет только текст субтитров; "
                                      "исправления подмешиваются в подсказку Whisper (новый анализ)")
                            )
                            burn_hook_title = gr.Checkbox(
                                value=False,
                                label="Заголовок-хук LLM в кадре",
                                info=("Первые 4 секунды клипа вверху по центру показывается заголовок "
                                      "от нейросети (нужен LLM-отбор с заголовками)")
                            )
                            post_template = gr.Textbox(
                                value="",
                                lines=3,
                                label="Шаблон описания поста",
                                placeholder="Подпишитесь на канал! #шортс #стрим",
                                info=("Добавляется под заголовком клипа в .txt рядом с MP4 "
                                      "и в карточке с кнопкой копирования")
                            )
                        with gr.Group(elem_classes=["sub-card"]):
                            gr.Markdown("📨 Доставка в Telegram", elem_classes=["panel-title"])
                            tg_enabled = gr.Checkbox(
                                value=False,
                                label="Отправлять готовые клипы в Telegram",
                                info=("Каждый готовый MP4 уходит боту вместе с описанием поста; "
                                      "лимит Bot API — 49.5 МБ на файл")
                            )
                            with gr.Row():
                                tg_bot_token = gr.Textbox(
                                    value="",
                                    type="password",
                                    label="Токен Telegram-бота",
                                    placeholder="Токен от @BotFather или из .env",
                                    info="Можно не заполнять, если задан TELEGRAM_BOT_TOKEN в .env"
                                )
                                tg_chat_id = gr.Textbox(
                                    value="",
                                    label="Telegram Chat ID",
                                    placeholder="Ваш Chat ID, например 123456789",
                                    info="Можно не заполнять, если задан TELEGRAM_CHAT_ID в .env"
                                )
                            with gr.Row():
                                tg_test_btn = gr.Button("📨 Тест Telegram", size="sm")
                            tg_test_status = gr.Markdown("", elem_classes=["preset-status"])

                    # ------------------------------------------------------------------
                    # 4. LLM and channel farm
                    # ------------------------------------------------------------------
                    with gr.Tab("🤖 Нейросеть и 🚜 Ферма"):
                        with gr.Group(elem_classes=["sub-card"]):
                            gr.Markdown("🧠 Провайдер и доступ", elem_classes=["panel-title"])
                            llm_provider = gr.Dropdown(
                                choices=list(a.LLM_PROVIDERS.keys()),
                                value=a.DEFAULT_LLM_PROVIDER,
                                filterable=False,
                                label="Провайдер LLM",
                                info="Groq / Cerebras / OpenRouter — облако, Ollama — локально и без лимитов"
                            )
                            with gr.Row():
                                llm_model = gr.Textbox(
                                    value=a.LLM_PROVIDERS[a.DEFAULT_LLM_PROVIDER]["model"],
                                    label="Модель",
                                    info="Любой id модели у выбранного провайдера"
                                )
                                llm_key_input = gr.Textbox(
                                    value=a.os.environ.get(
                                        a.LLM_PROVIDERS[a.DEFAULT_LLM_PROVIDER]["key_env"], ""),
                                    type="password",
                                    label="API Key провайдера",
                                    info="Для Ollama не нужен; можно задать в .env (GROQ_API_KEY и т.п.)"
                                )
                            llm_base_url = gr.Textbox(
                                value=a.LLM_PROVIDERS[a.DEFAULT_LLM_PROVIDER]["base_url"],
                                label="Base URL (OpenAI-совместимый)",
                                info="Подставляется автоматически при смене провайдера"
                            )
                        with gr.Group(elem_classes=["sub-card"]):
                            gr.Markdown("✨ Умный отбор", elem_classes=["panel-title"])
                            use_llm = gr.Checkbox(
                                value=bool(a.llm_api_key(a.DEFAULT_LLM_PROVIDER)),
                                label="Умный LLM-отбор моментов",
                                info="Оценка батчами в пределах бюджета: отсев рекламы, хук, заголовки клипов"
                            )
                            llm_custom_rules = gr.Textbox(
                                value="",
                                lines=4,
                                label="Особые правила для LLM",
                                placeholder=("например: сильнее любим эмоциональные моменты; "
                                             "не предлагать политику и ссоры; заголовки до 40 символов"),
                                info=("Добавляются в конец системной инструкции; смена правил "
                                      "сбрасывает кэш оценок LLM")
                            )
                            viral_hooks = gr.Checkbox(
                                value=False,
                                label="Вирусные хуки для заголовков",
                                info=("LLM пишет дерзкий кликбейтный заголовок на 2–5 слов в стиле "
                                      "Shorts/TikTok; кэш оценок для этого режима отдельный")
                            )
                            llm_vision = gr.Checkbox(
                                value=False,
                                label="Показывать LLM кадры из видео (Vision)",
                                info=("Прикрепляет к запросу 3 стоп-кадра фрагмента (20 %, 50 %, "
                                      "80 %) в OpenAI-совместимом формате, чтобы модель оценивала "
                                      "визуальный экшен; кэш оценок для Vision отдельный")
                            )
                        with gr.Group(elem_classes=["sub-card"]):
                            gr.Markdown("🚜 Ферма каналов", elem_classes=["panel-title"])
                            farm_channels = gr.Textbox(
                                value="",
                                lines=3,
                                label="Каналы стримеров (по одному URL в строке)",
                                placeholder=("https://www.twitch.tv/...\n"
                                             "https://www.youtube.com/@...\n"
                                             "https://kick.com/..."),
                                info=("Twitch, YouTube, Kick. Ферма следит за эфирами, автоматически "
                                      "скачивает и нарезает клипы текущими настройками из вкладок.")
                            )
                            with gr.Row():
                                farm_interval = gr.Number(value=60, precision=0,
                                                          label="Интервал проверки (сек)",
                                                          info="Минимум 10 секунд")
                                farm_capture = gr.Number(value=900, precision=0,
                                                         label="Запись эфира (сек)",
                                                         info="Размер чанка при потоковой нарезке; 0 — чанк 600 с")
                                farm_quality = gr.Dropdown(choices=["1080p", "720p"], value="1080p",
                                                           filterable=False, label="Качество загрузки")
                            farm_stream_chunks = gr.Checkbox(
                                value=True,
                                label="Потоковая нарезка эфира кусками",
                                info=("Пока канал в эфире, ферма скачивает чанки по «Запись эфира» "
                                      "секунд, сразу нарезает их, отправляет в Telegram и удаляет "
                                      "исходник, затем берёт следующий кусок; для Twitch параллельно "
                                      "считается активность чата")
                            )
                            with gr.Row():
                                farm_start_btn = gr.Button("🚜 Запустить ферму", variant="primary")
                                farm_stop_btn = gr.Button("🛑 Остановить ферму", variant="stop")
                            farm_status = gr.Markdown(
                                "⚪ Ферма остановлена. Добавьте каналы и нажмите «Запустить ферму».",
                                elem_classes=["preset-status"]
                            )
                            farm_log = gr.Textbox(label="Журнал фермы", lines=6, interactive=False)
                            farm_refresh_btn = gr.Button("🔄 Обновить статус", size="sm")
                        llm_provider.change(
                            fn=a.llm_provider_fields,
                            inputs=[llm_provider],
                            outputs=[llm_model, llm_base_url, llm_key_input]
                        )

                with gr.Row(elem_classes=["action-row"]):
                    cut_btn = gr.Button("⚡ Нарезать клипы", variant="primary",
                                        elem_classes=["accent-btn"])
                    stop_btn = gr.Button("🛑 остановить бурмалду", variant="stop",
                                         elem_classes=["danger-btn"])

            with gr.Column(scale=1, elem_classes=["right-panel"]):
                gr.Markdown("🔥 Готовые вертикальные клипы", elem_classes=["panel-title"])
                pipeline_status = gr.HTML(value="Готов к обработке.", elem_id="pipeline-status")
                pipeline_payload = gr.HTML(value="", visible=False)
                clips_feed = a.make_clips_feed()
                with gr.Row():
                    open_folder_btn = gr.Button("📂 Открыть папку output", size="sm")
                folder_status = gr.Markdown("", elem_classes=["preset-status"])
                disk_status = gr.Markdown("", elem_classes=["preset-status"])
                file_output = gr.Files(label="Файлы для скачивания", visible=True)
                with gr.Group(elem_classes=["sub-card", "review-card"]):
                    gr.Markdown("📝 Ревью кандидатов", elem_classes=["panel-title"])
                    review_status = gr.Markdown(
                        "Включите «Ревью кандидатов перед рендером» во вкладке нарезки.",
                        elem_classes=["preset-status"])
                    review_selection = gr.CheckboxGroup(choices=[], value=[],
                                                        label="Кандидаты для рендера")
                    review_current = gr.Dropdown(choices=[], value=None,
                                                 label="Кандидат для сдвига границ")
                    review_player = gr.HTML(value="", elem_classes=["review-player"])
                    review_shift_buttons = []
                    for edge, title in (("start", "Начало"), ("end", "Конец")):
                        with gr.Row(elem_classes=["shift-grid"]):
                            for delta in (-2, -1, 1, 2):
                                review_shift_buttons.append((edge, delta, gr.Button(
                                    "%s %+dс" % (title, delta), size="sm",
                                    elem_classes=["pill-btn"])))
                    review_render = gr.Button("🎬 Рендерить выбранные", variant="primary")
                with gr.Group(elem_classes=["sub-card", "history-card"]):
                    gr.Markdown("📚 История output", elem_classes=["panel-title"])
                    history_refresh = gr.Button("🔄 Обновить историю", size="sm")
                    history_runs = gr.Dropdown(choices=[], value=None, label="Запуск из истории")
                    history_selection = gr.Dropdown(choices=[], value=None, label="Клип из истории")
                    history_preview = gr.HTML(value="", elem_classes=["history-preview"])
                    history_files = gr.Files(label="История — скачать выбранный клип")
                    history_open = gr.Button("📂 Открыть папку выбранного клипа", size="sm")
                    history_confirm = gr.Checkbox(value=False,
                                                  label="Подтверждаю удаление выбранного MP4")
                    history_delete = gr.Button("🗑 Удалить выбранный клип", size="sm",
                                               variant="stop")
                    history_status = gr.Markdown("", elem_classes=["preset-status"])
                    history_source = gr.Textbox(value="", label="Исходник для перерендера",
                                                placeholder=r"C:\Video\запись.mp4",
                                                info="Пусто — путь из рецепта; укажите, если файл переместили")
                    history_edit_load = gr.Button("✂️ Загрузить для правки", size="sm")
                    history_shift_buttons = []
                    for edge, title in (("start", "Начало"), ("end", "Конец")):
                        with gr.Row(elem_classes=["shift-grid"]):
                            for delta in (-2, -1, 1, 2):
                                history_shift_buttons.append((edge, delta, gr.Button(
                                    "%s %+dс" % (title, delta), size="sm",
                                    elem_classes=["pill-btn"])))
                    history_rerender = gr.Button("🔄 Перерендерить с текущими настройками",
                                                 variant="primary")
                    history_edit_status = gr.Markdown("", elem_classes=["preset-status"])

        profile_event = cut_btn.click(
            fn=a.prepare_content_profile,
            inputs=[content_profile], outputs=[], queue=True  # stop_btn cancels it: Gradio 6 refuses queue=False here
        )
        # an invalid dictionary raises here, so .success never starts the analysis
        workflow_event = profile_event.success(
            fn=a.prepare_workflow_options,
            inputs=[review_enabled, dictionary_text, llm_custom_rules, post_template, viral_hooks],
            outputs=[], queue=True
        )
        cut_event = workflow_event.success(
            fn=a.process_video,
            inputs=[
                video_input,
                local_path_input,
                juicy_threshold,
                target_length,
                margin_v,
                max_clips,
                range_start_input,
                range_end_input,
                clip_format,
                crop_offset,
                layout_mode,
                webcam_pos,
                webcam_height_pct,
                webcam_zoom,
                webcam_offset_x,
                webcam_offset_y,
                webcam_face_center,
                subtitle_style,
                subtitle_font_size,
                whisper_language,
                use_llm,
                llm_provider,
                llm_model,
                llm_base_url,
                llm_key_input,
                llm_vision,
                uniquify,
                burn_hook_title,
                viral_hooks,
                retention_style,
                tg_enabled,
                tg_bot_token,
                tg_chat_id,
                midroll_enabled,
                midroll_path
            ],
            outputs=[pipeline_payload, file_output]
        )
        pipeline_payload.change(fn=a.split_pipeline_payload, inputs=[pipeline_payload],
                                outputs=[pipeline_status, clips_feed], queue=False)

        # every setting a render reads, in the order render_review_selection expects them
        render_settings = [clip_format, crop_offset, layout_mode, webcam_pos, webcam_height_pct,
                           webcam_zoom, webcam_face_center, webcam_offset_x, webcam_offset_y,
                           subtitle_style, subtitle_font_size, margin_v, dictionary_text,
                           content_profile, uniquify, burn_hook_title, viral_hooks,
                           llm_custom_rules, post_template, retention_style,
                           tg_enabled, tg_bot_token, tg_chat_id, midroll_enabled, midroll_path]
        cut_event.then(fn=a.show_review,
                       outputs=[review_selection, review_current, review_status, review_player])
        review_current.change(fn=a.review_preview, inputs=[review_current], outputs=[review_player],
                              queue=False)
        for edge, delta, button in review_shift_buttons:
            button.click(fn=a.review_shift_handler(edge, delta),
                         inputs=[review_current, review_selection],
                         outputs=[review_selection, review_current, review_status, review_player])
        review_event = review_render.click(fn=a.render_review_selection,
                                           inputs=[review_selection] + render_settings,
                                           outputs=[pipeline_payload, file_output])
        history_edit_load.click(fn=a.load_history_edit, inputs=[history_selection, history_source],
                                outputs=[history_edit_status])
        for edge, delta, button in history_shift_buttons:
            button.click(fn=a.history_shift_handler(edge, delta), outputs=[history_edit_status])
        rerender_event = history_rerender.click(fn=a.rerender_history_clip,
                                                inputs=render_settings,
                                                outputs=[pipeline_payload, file_output])
        download_event = url_download_btn.click(
            fn=a.download_from_url,
            inputs=[url_input, url_quality],
            outputs=[local_path_input, url_status, preview_state],
            queue=True
        )

        farm_timer = gr.Timer(value=2.0, render=False)
        farm_inputs = [
            farm_channels, farm_interval, farm_capture, farm_quality,
            content_profile, target_length, juicy_threshold, max_clips, clip_format,
            crop_offset, layout_mode, webcam_pos, webcam_height_pct, webcam_zoom,
            webcam_face_center, webcam_offset_x, webcam_offset_y, subtitle_style,
            subtitle_font_size, margin_v, whisper_language, dictionary_text,
            burn_hook_title, post_template, review_enabled, use_llm, llm_provider,
            llm_model, llm_base_url, llm_key_input, llm_vision, llm_custom_rules,
            viral_hooks, uniquify, retention_style, tg_enabled, tg_bot_token,
            tg_chat_id, midroll_enabled, midroll_path, farm_stream_chunks,
        ]
        tg_test_btn.click(fn=a.send_telegram_test, inputs=[tg_bot_token, tg_chat_id],
                          outputs=[tg_test_status])
        farm_start_btn.click(fn=a.start_farm, inputs=farm_inputs,
                             outputs=[farm_status, farm_log])
        farm_stop_btn.click(fn=a.stop_farm, inputs=[],
                            outputs=[farm_status, farm_log])
        farm_refresh_btn.click(fn=a.refresh_farm_status, inputs=[],
                               outputs=[farm_status, farm_log])
        farm_timer.tick(fn=a.refresh_farm_status, inputs=[],
                        outputs=[farm_status, farm_log], queue=False)

        stop_btn.click(
            fn=a.stop_processing,
            inputs=[],
            outputs=[],
            cancels=[profile_event, workflow_event, cut_event, review_event, rerender_event,
                     download_event],
            queue=True
        )

        preset_save_btn.click(
            fn=a.ui_save_full_preset,
            inputs=[
                preset_name_input,
                preset_confirm,
                content_profile,
                clip_format,
                crop_offset,
                layout_mode,
                webcam_pos,
                webcam_height_pct,
                webcam_zoom,
                webcam_face_center,
                webcam_offset_x,
                webcam_offset_y,
                subtitle_style,
                subtitle_font_size,
                margin_v,
                uniquify,
                burn_hook_title,
                viral_hooks,
                retention_style
            ],
            outputs=[preset_dropdown, preset_status, preset_confirm]
        )

        preset_delete_btn.click(
            fn=a.ui_delete_full_preset,
            inputs=[preset_dropdown, preset_confirm],
            outputs=[preset_dropdown, preset_status, preset_confirm]
        )

        preset_dropdown.change(
            fn=a.ui_apply_full_preset,
            inputs=[preset_dropdown],
            outputs=[
                clip_format,
                crop_offset,
                layout_mode,
                webcam_pos,
                webcam_height_pct,
                webcam_zoom,
                webcam_face_center,
                webcam_offset_x,
                webcam_offset_y,
                subtitle_style,
                subtitle_font_size,
                margin_v,
                uniquify,
                burn_hook_title,
                viral_hooks,
                retention_style,
                content_profile,
                preset_status
            ]
        )

        preset_widgets = [clip_format, crop_offset, layout_mode, webcam_pos, webcam_height_pct,
                          webcam_zoom, webcam_face_center, webcam_offset_x, webcam_offset_y,
                          subtitle_style, subtitle_font_size, margin_v, uniquify, burn_hook_title,
                          viral_hooks, retention_style]
        builtin_apply.click(fn=a.ui_apply_builtin, inputs=[builtin_dropdown],
                            outputs=preset_widgets + [content_profile, preset_status])

        preview_settings = [clip_format, layout_mode, crop_offset, webcam_pos, webcam_height_pct,
                            webcam_zoom, webcam_offset_x, webcam_offset_y, webcam_face_center, margin_v,
                            retention_style]
        preview_outputs = [preview_image, preview_composition, preview_status, preview_state]
        preview_btn.click(fn=a.refresh_preview,
                          inputs=[video_input, local_path_input, preview_seconds, preview_state] + preview_settings,
                          outputs=preview_outputs, concurrency_id="still-preview", concurrency_limit=1)
        gr.on(triggers=[widget.change for widget in preview_settings], fn=a.redraw_preview,
              inputs=[preview_state] + preview_settings, outputs=preview_outputs,
              trigger_mode="always_last", concurrency_id="still-preview", concurrency_limit=1)
        gr.on(triggers=[video_input.change, preview_seconds.change, local_path_input.submit],
              fn=a.refresh_preview,
              inputs=[video_input, local_path_input, preview_seconds, preview_state] + preview_settings,
              outputs=preview_outputs, trigger_mode="always_last",
              concurrency_id="still-preview", concurrency_limit=1)
        local_path_input.input(fn=a.invalidate_preview, outputs=preview_outputs, queue=False)

        open_folder_btn.click(
            fn=a.open_output_folder,
            inputs=[],
            outputs=[folder_status]
        ).then(fn=a.disk_free_summary, outputs=[disk_status])
        history_refresh.click(fn=a.refresh_output_history, inputs=[history_runs],
                              outputs=[history_runs, history_status])
        demo.load(fn=a.refresh_output_history, outputs=[history_runs, history_status])
        demo.load(fn=a.disk_free_summary, outputs=[disk_status])
        for finished in (cut_event, review_event, rerender_event):
            finished.then(fn=a.refresh_output_history, inputs=[history_runs],
                          outputs=[history_runs, history_status])
            finished.then(fn=a.disk_free_summary, outputs=[disk_status])
        history_runs.change(fn=a.history_clip_choices, inputs=[history_runs],
                            outputs=[history_selection])
        history_selection.change(fn=a.show_history_clip, inputs=[history_selection],
                                 outputs=[history_preview, history_files])
        history_open.click(fn=a.open_history_folder, inputs=[history_selection],
                           outputs=[history_status])
        history_delete.click(fn=a.delete_history_clip, inputs=[history_selection, history_confirm],
                             outputs=[history_status, history_confirm, history_selection,
                                      history_preview, history_files, history_runs])

    # The UI used to be built at module level in app.py, so tests and external
    # callers still reach widgets as app.<widget_name>. Keep that contract.
    components = {
        "video_input": video_input, "local_path_input": local_path_input,
        "url_input": url_input, "url_quality": url_quality,
        "url_download_btn": url_download_btn, "url_status": url_status,
        "preset_dropdown": preset_dropdown, "preset_name_input": preset_name_input,
        "preset_save_btn": preset_save_btn, "preset_delete_btn": preset_delete_btn,
        "preset_confirm": preset_confirm, "preset_status": preset_status,
        "builtin_dropdown": builtin_dropdown, "builtin_apply": builtin_apply,
        "clip_format": clip_format, "crop_offset": crop_offset, "layout_mode": layout_mode,
        "retention_style": retention_style, "webcam_pos": webcam_pos,
        "webcam_height_pct": webcam_height_pct, "webcam_zoom": webcam_zoom,
        "webcam_face_center": webcam_face_center, "webcam_offset_x": webcam_offset_x,
        "webcam_offset_y": webcam_offset_y, "uniquify": uniquify,
        "midroll_enabled": midroll_enabled, "midroll_path": midroll_path,
        "preview_seconds": preview_seconds, "preview_btn": preview_btn,
        "preview_image": preview_image, "preview_composition": preview_composition,
        "preview_state": preview_state, "preview_status": preview_status,
        "content_profile": content_profile, "target_length": target_length,
        "juicy_threshold": juicy_threshold, "max_clips": max_clips,
        "range_start_input": range_start_input, "range_end_input": range_end_input,
        "whisper_language": whisper_language, "review_enabled": review_enabled,
        "subtitle_style": subtitle_style, "subtitle_font_size": subtitle_font_size,
        "margin_v": margin_v, "dictionary_text": dictionary_text,
        "burn_hook_title": burn_hook_title, "post_template": post_template,
        "tg_enabled": tg_enabled, "tg_bot_token": tg_bot_token, "tg_chat_id": tg_chat_id,
        "tg_test_btn": tg_test_btn, "tg_test_status": tg_test_status,
        "llm_provider": llm_provider, "llm_model": llm_model, "llm_key_input": llm_key_input,
        "llm_base_url": llm_base_url, "use_llm": use_llm,
        "llm_custom_rules": llm_custom_rules, "viral_hooks": viral_hooks,
        "llm_vision": llm_vision,
        "farm_channels": farm_channels, "farm_interval": farm_interval,
        "farm_capture": farm_capture, "farm_quality": farm_quality,
        "farm_stream_chunks": farm_stream_chunks, "farm_start_btn": farm_start_btn,
        "farm_stop_btn": farm_stop_btn, "farm_status": farm_status, "farm_log": farm_log,
        "farm_refresh_btn": farm_refresh_btn,
        "cut_btn": cut_btn, "stop_btn": stop_btn, "pipeline_status": pipeline_status,
        "pipeline_payload": pipeline_payload, "clips_feed": clips_feed,
        "open_folder_btn": open_folder_btn, "folder_status": folder_status,
        "disk_status": disk_status, "file_output": file_output,
        "review_status": review_status, "review_selection": review_selection,
        "review_current": review_current, "review_player": review_player,
        "review_render": review_render, "history_refresh": history_refresh,
        "history_runs": history_runs, "history_selection": history_selection,
        "history_preview": history_preview, "history_files": history_files,
        "history_open": history_open, "history_confirm": history_confirm,
        "history_delete": history_delete, "history_status": history_status,
        "history_source": history_source, "history_edit_load": history_edit_load,
        "history_rerender": history_rerender, "history_edit_status": history_edit_status,
    }
    for name, component in components.items():
        setattr(app_module, name, component)

    return demo
