(function () {
  'use strict';

  var $ = function (id) { return document.getElementById(id); };
  var VIDEO_EXTENSIONS = ['.mp4', '.mkv', '.mov', '.webm', '.m4v', '.avi', '.mpg', '.mpeg', '.ts'];
  var POLL_DELAY_MS = 500;
  var PRESET_FIELDS = [
    'clip_format', 'crop_offset', 'layout_mode', 'webcam_pos', 'webcam_height_pct',
    'webcam_zoom', 'webcam_face_center', 'webcam_offset_x', 'webcam_offset_y',
    'subtitle_style', 'subtitle_font_size', 'margin_v', 'uniquify', 'burn_hook_title',
    'viral_hooks', 'retention_style'
  ];
  var SELECT_FIELDS = {
    whisper_language: 'whisper_language',
    layout_mode: 'layout_mode',
    crop_offset: 'crop_offset',
    webcam_pos: 'webcam_pos',
    subtitle_style: 'subtitle_style',
    retention_style: 'retention_style',
    llm_provider: 'llm_provider'
  };
  var TEXT_FIELDS = [
    'llm_model', 'llm_base_url', 'llm_custom_rules', 'dictionary_text', 'post_template',
    'midroll_path', 'range_start_input', 'range_end_input', 'tg_chat_id'
  ];
  var RANGE_FIELDS = [
    'target_length', 'juicy_threshold', 'max_clips', 'webcam_height_pct', 'webcam_zoom',
    'webcam_offset_x', 'webcam_offset_y', 'subtitle_font_size'
  ];
  var NUMBER_FIELDS = ['margin_v', 'preview_seconds'];
  var BOOL_FIELDS = [
    'webcam_face_center', 'uniquify', 'review_enabled', 'burn_hook_title', 'midroll_enabled',
    'use_llm', 'viral_hooks', 'llm_vision', 'tg_enabled'
  ];

  var state = {
    bootstrap: {},
    presets: {},
    profiles: [],
    source: null,
    activeJob: null,
    lastCutSession: '',
    clips: [],
    currentClip: null,
    reviewSession: '',
    reviewCandidates: [],
    reviewSelected: new Set(),
    pending: {
      cut: false, download: false, reviewRender: false, shift: false, stop: false,
      upload: false, still: false
    },
    clipsLoading: false,
    dragDepth: 0,
    providerRequest: 0
  };

  function isWarning(text) {
    var value = String(text || '').trim();
    return /^[⚠❌🛑⏳‼]/.test(value);
  }

  function cleanText(value) {
    return String(value == null ? '' : value)
      .replace(/<br\s*\/?>/gi, '\n')
      .replace(/<[^>]*>/g, ' ')
      .replace(/\*\*|`/g, '')
      .replace(/[ \t]+/g, ' ')
      .replace(/\n{3,}/g, '\n\n')
      .trim();
  }

  function make(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function basename(path) {
    var parts = String(path || '').split(/[\\/]/);
    return parts[parts.length - 1] || String(path || '');
  }

  function normalizePath(path) {
    return String(path || '').trim().replace(/^["']+|["']+$/g, '').replace(/\//g, '\\').toLowerCase();
  }

  function formatSize(bytes) {
    var value = Number(bytes);
    if (!isFinite(value) || value < 0) return '';
    var units = ['Б', 'КБ', 'МБ', 'ГБ', 'ТБ'];
    var index = 0;
    while (value >= 1024 && index < units.length - 1) { value /= 1024; index += 1; }
    return (index === 0 ? String(Math.round(value)) : value.toFixed(1)) + ' ' + units[index];
  }

  function formatTime(seconds) {
    var value = Number(seconds);
    if (!isFinite(value) || value < 0) return '00:00';
    var total = Math.floor(value);
    var hours = Math.floor(total / 3600);
    var minutes = Math.floor((total % 3600) / 60);
    var secs = total % 60;
    var mm = String(minutes).padStart(2, '0');
    var ss = String(secs).padStart(2, '0');
    return hours > 0 ? String(hours).padStart(2, '0') + ':' + mm + ':' + ss : mm + ':' + ss;
  }

  function formatDuration(seconds) {
    var value = Number(seconds);
    if (!isFinite(value) || value < 0) return '';
    if (value < 60) return Math.max(1, Math.round(value)) + ' с';
    return formatTime(value);
  }

  function pluralClips(count) {
    var n = Math.abs(Math.trunc(count));
    var mod10 = n % 10;
    var mod100 = n % 100;
    if (mod10 === 1 && mod100 !== 11) return 'клип';
    if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return 'клипа';
    return 'клипов';
  }

  async function api(path, options) {
    var opts = options || {};
    var init = { method: opts.method || 'GET', headers: {}, cache: 'no-store' };
    if (opts.body !== undefined) {
      if (opts.isForm) {
        init.body = opts.body;
      } else {
        init.headers['Content-Type'] = 'application/json';
        init.body = JSON.stringify(opts.body);
      }
    }
    var response;
    try {
      response = await fetch(path, init);
    } catch (_networkError) {
      var netError = new Error('Нет соединения с сервером. Проверьте, что приложение запущено.');
      netError.status = 0;
      netError.data = null;
      throw netError;
    }
    var raw = '';
    try {
      raw = await response.text();
    } catch (_readError) {
      throw new Error('Не удалось прочитать ответ сервера.');
    }
    var data = null;
    if (raw) {
      try { data = JSON.parse(raw); } catch (_parseError) { data = null; }
    }
    if (!response.ok) {
      var detail = data && (data.error || data.status || (typeof data.detail === 'string' ? data.detail : ''));
      var message = detail ? cleanText(detail) : 'Ошибка сервера (' + response.status + ').';
      var error = new Error(message);
      error.status = response.status;
      error.data = data;
      throw error;
    }
    if (data === null) {
      if (!raw) return {};
      throw new Error('Сервер вернул некорректный ответ.');
    }
    return data;
  }

  function errorMessage(error, fallback) {
    if (error && error.data && (error.data.error || error.data.status)) {
      return cleanText(error.data.error || error.data.status);
    }
    return cleanText(error && error.message ? error.message : (fallback || 'Неизвестная ошибка.'));
  }

  function showToast(message, type) {
    var text = cleanText(message);
    if (!text) return;
    var stack = $('toast_stack');
    if (!stack) return;
    var toast = make('div', 'toast', text);
    if (type === 'error' || (!type && isWarning(text))) toast.classList.add('is-error');
    while (stack.children.length >= 4) stack.removeChild(stack.firstElementChild);
    stack.appendChild(toast);
    var remove = function () { if (toast.parentNode === stack) stack.removeChild(toast); };
    toast.addEventListener('click', remove);
    window.setTimeout(remove, 6500);
  }

  /* ---------- settings form ---------- */

  function fillSelect(id, choices, placeholder) {
    var select = $(id);
    if (!select) return;
    var previous = select.value;
    select.replaceChildren();
    if (placeholder !== undefined) {
      var first = make('option', '', placeholder);
      first.value = '';
      select.appendChild(first);
    }
    (Array.isArray(choices) ? choices : []).forEach(function (choice) {
      if (choice === null || choice === undefined) return;
      var option = make('option', '', String(choice));
      option.value = String(choice);
      select.appendChild(option);
    });
    if (previous && Array.prototype.some.call(select.options, function (o) { return o.value === previous; })) {
      select.value = previous;
    }
  }

  function fillPresetSelect(choices, selected) {
    var options = Array.isArray(choices) ? choices : Object.keys(state.presets || {});
    fillSelect('preset_select', options, '— выберите пресет —');
    var select = $('preset_select');
    if (selected && options.indexOf(selected) !== -1) select.value = selected;
    $('side_presets').textContent = String(options.length);
  }

  function setSelectValue(id, value) {
    var select = $(id);
    if (!select || value === null || value === undefined) return;
    var text = String(value);
    var exists = Array.prototype.some.call(select.options, function (o) { return o.value === text; });
    if (exists) select.value = text;
  }

  function renderProfileCards() {
    var host = $('profile_cards');
    host.replaceChildren();
    state.profiles.forEach(function (profile) {
      var key = String(profile.key);
      var button = make('button', 'mode-card');
      button.type = 'button';
      button.dataset.profile = key;
      button.appendChild(make('span', 'mode-title', profile.label || key));
      button.appendChild(make('span', 'mode-sub', key === 'game' ? 'Игровые стримы' : key === 'talk' ? 'Живое общение' : key === 'podcast' ? 'Длинные разговоры' : key));
      host.appendChild(button);
    });
    syncModeCards();
  }

  function syncFormatCards() {
    var value = $('clip_format').value || '9:16';
    Array.prototype.forEach.call($('format_cards').querySelectorAll('[data-format]'), function (button) {
      var active = button.dataset.format === value;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    syncPhoneRatio();
  }

  function syncModeCards() {
    var profile = $('content_profile').value || 'game';
    Array.prototype.forEach.call($('profile_cards').querySelectorAll('[data-profile]'), function (button) {
      var active = button.dataset.profile === profile;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    syncFormatCards();
  }

  function syncPhoneRatio() {
    var badge = document.querySelector('.phone-ratio');
    if (!badge) return;
    badge.textContent = state.currentClip && state.currentClip.format ? String(state.currentClip.format) : ($('clip_format').value || '9:16');
  }

  function syncLabels() {
    $('target_length_val').textContent = $('target_length').value + ' сек';
    $('juicy_threshold_val').textContent = $('juicy_threshold').value;
    var maxClips = Number($('max_clips').value);
    $('max_clips_val').textContent = maxClips > 0 ? maxClips + ' ' + pluralClips(maxClips) : '0 — без лимита';
    $('webcam_height_pct_val').textContent = $('webcam_height_pct').value + '%';
    var zoom = Number($('webcam_zoom').value);
    $('webcam_zoom_val').textContent = isFinite(zoom) ? String(Number(zoom.toFixed(2))) : $('webcam_zoom').value;
    $('webcam_offset_x_val').textContent = $('webcam_offset_x').value + '%';
    $('webcam_offset_y_val').textContent = $('webcam_offset_y').value + '%';
    $('subtitle_font_size_val').textContent = $('subtitle_font_size').value + ' px';
  }

  function applyValues(values) {
    if (!values || typeof values !== 'object') return;
    Object.keys(SELECT_FIELDS).forEach(function (id) {
      if (Object.prototype.hasOwnProperty.call(values, id)) setSelectValue(id, values[id]);
    });
    TEXT_FIELDS.forEach(function (id) {
      if (Object.prototype.hasOwnProperty.call(values, id) && values[id] !== undefined && values[id] !== null) {
        $(id).value = String(values[id]);
      }
    });
    RANGE_FIELDS.concat(NUMBER_FIELDS).forEach(function (id) {
      if (Object.prototype.hasOwnProperty.call(values, id) && values[id] !== undefined && values[id] !== null) {
        var number = Number(values[id]);
        if (isFinite(number)) $(id).value = String(number);
      }
    });
    BOOL_FIELDS.forEach(function (id) {
      if (Object.prototype.hasOwnProperty.call(values, id)) $(id).checked = Boolean(values[id]);
    });
    if (values.clip_format) {
      var format = String(values.clip_format);
      var knownFormat = Array.prototype.some.call($('format_cards').querySelectorAll('[data-format]'), function (b) { return b.dataset.format === format; });
      if (knownFormat) $('clip_format').value = format;
    }
    if (values.content_profile) {
      var rawProfile = String(values.content_profile);
      var match = state.profiles.find(function (p) { return p.key === rawProfile || p.label === rawProfile; });
      if (match) $('content_profile').value = String(match.key);
    }
    syncLabels();
    syncModeCards();
  }

  function readNumber(id, fallback) {
    var raw = $(id).value;
    if (raw === '' || raw === null || raw === undefined) return fallback;
    var number = Number(raw);
    return isFinite(number) ? number : fallback;
  }

  function readChecked(id) {
    var node = $(id);
    return Boolean(node && node.checked);
  }

  function collectPayload() {
    var code = function (id) { return $(id).value; };
    var payload = {
      clip_format: code('clip_format') || '9:16',
      crop_offset: code('crop_offset'),
      layout_mode: code('layout_mode'),
      webcam_pos: code('webcam_pos'),
      webcam_height_pct: readNumber('webcam_height_pct', 30),
      webcam_zoom: readNumber('webcam_zoom', 1.35),
      webcam_face_center: readChecked('webcam_face_center'),
      webcam_offset_x: readNumber('webcam_offset_x', 0),
      webcam_offset_y: readNumber('webcam_offset_y', 0),
      subtitle_style: code('subtitle_style'),
      subtitle_font_size: readNumber('subtitle_font_size', 68),
      margin_v: readNumber('margin_v', 420),
      uniquify: readChecked('uniquify'),
      burn_hook_title: readChecked('burn_hook_title'),
      viral_hooks: readChecked('viral_hooks'),
      retention_style: code('retention_style'),
      content_profile: code('content_profile') || 'game',
      juicy_threshold: readNumber('juicy_threshold', 75),
      target_length: readNumber('target_length', 40),
      max_clips: readNumber('max_clips', 0),
      range_start_input: code('range_start_input'),
      range_end_input: code('range_end_input'),
      whisper_language: code('whisper_language'),
      review_enabled: readChecked('review_enabled'),
      use_llm: readChecked('use_llm'),
      llm_provider: code('llm_provider'),
      llm_model: code('llm_model'),
      llm_base_url: code('llm_base_url'),
      llm_key_input: code('llm_key_input'),
      llm_vision: readChecked('llm_vision'),
      llm_custom_rules: code('llm_custom_rules'),
      dictionary_text: code('dictionary_text'),
      post_template: code('post_template'),
      tg_enabled: readChecked('tg_enabled'),
      tg_bot_token: code('tg_bot_token'),
      tg_chat_id: code('tg_chat_id'),
      midroll_enabled: readChecked('midroll_enabled'),
      midroll_path: code('midroll_path'),
      preview_seconds: readNumber('preview_seconds', 0),
      upload_path: '',
      local_path: ''
    };
    if (state.source && state.source.kind === 'upload') payload.upload_path = state.source.path;
    if (state.source && state.source.kind === 'local') payload.local_path = state.source.path;
    return payload;
  }

  function collectPresetValues() {
    var payload = collectPayload();
    var values = {};
    PRESET_FIELDS.forEach(function (field) { values[field] = payload[field]; });
    values.content_profile = payload.content_profile;
    return values;
  }

  /* ---------- player and source ---------- */

  function clearStill() {
    var layer = $('still_layer');
    layer.classList.add('hidden');
    $('still_image').removeAttribute('src');
  }

  function updatePlayerTime() {
    var video = $('player_video');
    var current = isFinite(video.currentTime) ? video.currentTime : 0;
    var duration = isFinite(video.duration) ? video.duration : 0;
    $('player_time').textContent = formatTime(current) + ' / ' + formatTime(duration);
  }

  function syncPlayLabel() {
    var video = $('player_video');
    $('player_play').textContent = video.paused || video.ended ? '▶ Воспроизвести' : '⏸ Пауза';
  }

  function syncMuteLabel() {
    var video = $('player_video');
    var button = $('player_mute');
    button.textContent = video.muted ? '🔇 Звук' : '🔊 Звук';
    var label = video.muted ? 'Включить звук' : 'Отключить звук';
    button.setAttribute('aria-label', label);
    button.setAttribute('aria-pressed', video.muted ? 'false' : 'true');
    button.title = label;
  }

  function clearPlayerCopy() {
    $('player_copy').classList.add('hidden');
    $('player_post').textContent = '';
  }

  function setSource(source) {
    var video = $('player_video');
    video.pause();
    state.source = source;
    state.currentClip = null;
    clearStill();
    clearPlayerCopy();
    $('dropzone').classList.remove('is-dragover');
    state.dragDepth = 0;
    $('drop_overlay').classList.add('hidden');
    video.src = source.url;
    video.load();
    $('player_label').textContent = 'Превью';
    $('player_kind').textContent = 'исходник';
    $('player_current').textContent = 'Исходник · ' + source.name;
    $('player_time').textContent = '00:00 / 00:00';
    $('player_play').textContent = '▶ Воспроизвести';
    $('source_file_info').textContent = source.name + (source.size ? ' · ' + formatSize(source.size) : '');
    if (source.kind === 'local') {
      $('local_path').value = source.path;
    } else {
      $('local_path').value = '';
    }
    syncPhoneRatio();
  }

  function resetPlayerToSource() {
    var video = $('player_video');
    clearStill();
    clearPlayerCopy();
    state.currentClip = null;
    if (state.source) {
      setSource(state.source);
      return;
    }
    video.pause();
    video.removeAttribute('src');
    video.load();
    $('drop_overlay').classList.remove('hidden');
    $('player_label').textContent = 'Превью';
    $('player_kind').textContent = 'нет файла';
    $('player_current').textContent = 'Клип не выбран';
    $('player_time').textContent = '00:00 / 00:00';
    $('player_play').textContent = '▶ Воспроизвести';
    syncPhoneRatio();
  }

  function isAllowedVideoFile(file) {
    if (!file) return false;
    var name = String(file.name || '').toLowerCase();
    var extOk = VIDEO_EXTENSIONS.some(function (ext) { return name.endsWith(ext); });
    return extOk || /^video\//i.test(String(file.type || ''));
  }

  async function uploadFile(file) {
    if (!file || state.pending.upload) return;
    if (!isAllowedVideoFile(file)) {
      var invalid = '⚠️ Неподдерживаемый формат файла. Выберите видео MP4, MKV, MOV, WEBM или TS.';
      $('source_file_info').textContent = invalid;
      showToast(invalid, 'error');
      return;
    }
    state.pending.upload = true;
    var button = $('upload_button');
    var oldLabel = button.textContent;
    button.disabled = true;
    button.textContent = 'Загрузка…';
    $('source_file_info').textContent = 'Загрузка: ' + file.name + '…';
    var form = new FormData();
    form.append('file', file, file.name);
    try {
      var result = await api('/app/api/upload', { method: 'POST', body: form, isForm: true });
      setSource({
        kind: 'upload',
        path: result.path,
        name: result.name || file.name,
        size: result.size,
        url: result.url
      });
      $('job_step_title').textContent = 'Видео загружено';
      $('job_status').textContent = 'Проверьте настройки и нажмите «Нарезать клипы» или «Проверить кадр».';
      showToast('Видео загружено: ' + (result.name || file.name));
    } catch (error) {
      var message = errorMessage(error, 'Не удалось загрузить видео.');
      $('source_file_info').textContent = message;
      showToast(message, 'error');
    } finally {
      state.pending.upload = false;
      button.disabled = false;
      button.textContent = oldLabel;
      $('upload_input').value = '';
    }
  }

  async function loadLocalSource(options) {
    var opts = options || {};
    var typed = $('local_path').value.trim();
    if (!typed) {
      showToast('⚠️ Укажите путь к видео на диске.', 'error');
      return false;
    }
    try {
      var result = await api('/app/api/source', { method: 'POST', body: { path: typed } });
      var path = result.path || typed;
      setSource({
        kind: 'local',
        path: path,
        name: result.name || basename(path),
        size: result.size,
        url: result.url
      });
      if (opts.notify) showToast('Видео выбрано: ' + (result.name || basename(path)));
      return true;
    } catch (error) {
      var message = errorMessage(error, 'Не удалось открыть файл.');
      if (opts.notify) $('source_file_info').textContent = message;
      showToast(message, 'error');
      return false;
    }
  }

  /** Resolves the path currently typed in the source field before an action. */
  async function resolveSourceForAction() {
    var typed = $('local_path').value.trim();
    if (typed) {
      if (state.source && state.source.kind === 'local' && normalizePath(typed) === normalizePath(state.source.path)) {
        return true;
      }
      return loadLocalSource({ notify: false });
    }
    return Boolean(state.source && state.source.kind === 'upload');
  }

  async function togglePlayback() {
    var video = $('player_video');
    if (!video.getAttribute('src')) {
      showToast('⚠️ Сначала выберите видео или готовый клип.', 'error');
      return;
    }
    if (video.paused || video.ended) {
      try {
        await video.play();
      } catch (_error) {
        showToast('⚠️ Не удалось воспроизвести видео в браузере. Возможно, формат не поддерживается.', 'error');
      }
    } else {
      video.pause();
    }
  }

  async function checkFrame() {
    if (state.activeJob) {
      showToast('Дождитесь завершения текущей задачи.');
      return;
    }
    if (state.pending.still) return;
    state.pending.still = true;
    var button = $('check_frame_btn');
    var oldLabel = button.textContent;
    button.disabled = true;
    button.textContent = 'Проверяю кадр…';
    try {
      var ok = await resolveSourceForAction();
      if (!ok) {
        var noSource = '⚠️ Сначала загрузите видео или укажите полный путь к файлу на диске.';
        $('job_status').textContent = noSource;
        $('job_step_title').textContent = 'Нужен источник';
        showToast(noSource, 'error');
        return;
      }
      var result = await api('/app/api/still', { method: 'POST', body: collectPayload() });
      var status = cleanText(result.status || '');
      var image = result.composition || result.canvas || '';
      if (image) {
        $('still_image').src = image;
        $('still_layer').classList.remove('hidden');
      }
      if (image || !isWarning(status)) {
        $('job_status').textContent = status || 'Кадр построен.';
        $('job_step_title').textContent = 'Стоп-кадр';
        showToast(status || 'Кадр построен.');
      } else {
        var failed = status || '⚠️ Не удалось построить стоп-кадр.';
        $('job_status').textContent = failed;
        $('job_step_title').textContent = 'Кадр не построен';
        showToast(failed, 'error');
      }
    } catch (error) {
      var message = errorMessage(error, 'Не удалось построить стоп-кадр.');
      $('job_status').textContent = message;
      $('job_step_title').textContent = 'Ошибка кадра';
      showToast(message, 'error');
    } finally {
      state.pending.still = false;
      button.disabled = false;
      button.textContent = oldLabel;
    }
  }

  /* ---------- presets and provider ---------- */

  function providerApply(result) {
    if (result.model !== undefined) $('llm_model').value = String(result.model || '');
    if (result.base_url !== undefined) $('llm_base_url').value = String(result.base_url || '');
    $('llm_key_input').value = '';
    var hasKey = Boolean(result.has_key || result.key_configured || result.key);
    $('llm_key_input').placeholder = hasKey
      ? 'Ключ уже сохранён в окружении — оставьте поле пустым'
      : 'API-ключ не задан — введите его или добавьте в .env';
  }

  async function loadProvider(notify) {
    var provider = $('llm_provider').value;
    if (!provider) return;
    var requestId = ++state.providerRequest;
    var button = $('llm_provider_btn');
    var label = button.textContent;
    button.disabled = true;
    button.textContent = 'Загрузка…';
    try {
      var result = await api('/app/api/llm/provider', { method: 'POST', body: { provider: provider } });
      if (requestId !== state.providerRequest) return;
      providerApply(result);
      if (notify) showToast('Поля провайдера обновлены. Модель и адрес можно изменить вручную.');
    } catch (error) {
      if (requestId !== state.providerRequest) return;
      showToast(errorMessage(error, 'Не удалось получить настройки провайдера.'), 'error');
    } finally {
      if (requestId === state.providerRequest) {
        button.disabled = false;
        button.textContent = label;
      }
    }
  }

  function setPresetStatus(text, isError) {
    var node = $('preset_status');
    node.textContent = cleanText(text);
    node.classList.toggle('is-error', Boolean(isError));
  }

  async function applyPreset() {
    var name = $('preset_select').value;
    if (!name) {
      var warning = '⚠️ Выберите пресет.';
      setPresetStatus(warning, true);
      showToast(warning, 'error');
      return;
    }
    var button = $('preset_apply_btn');
    button.disabled = true;
    try {
      var result = await api('/app/api/presets/apply', { method: 'POST', body: { name: name } });
      applyValues(result.values || {});
      $('preset_name').value = name;
      setPresetStatus(result.status || 'Пресет применён.', false);
      showToast(result.status || 'Пресет применён.');
    } catch (error) {
      var message = errorMessage(error, 'Не удалось применить пресет.');
      setPresetStatus(message, true);
      showToast(message, 'error');
    } finally {
      button.disabled = false;
    }
  }

  function updatePresetInventory(result) {
    if (result.presets && typeof result.presets === 'object') state.presets = result.presets;
    state.bootstrap.presets = state.presets;
    var choices = Array.isArray(result.preset_choices) ? result.preset_choices : Object.keys(state.presets).sort();
    state.bootstrap.preset_choices = choices;
    return choices;
  }

  async function savePreset() {
    var name = $('preset_name').value.trim() || $('preset_select').value;
    if (!name) {
      var warning = '⚠️ Введите имя пресета — сохранять нечего.';
      setPresetStatus(warning, true);
      showToast(warning, 'error');
      return;
    }
    var button = $('preset_save_btn');
    var label = button.textContent;
    button.disabled = true;
    button.textContent = 'Сохранение…';
    try {
      var result = await api('/app/api/presets/save', {
        method: 'POST',
        body: { name: name, confirmed: readChecked('preset_confirm'), values: collectPresetValues() }
      });
      var choices = updatePresetInventory(result);
      fillPresetSelect(choices, name);
      $('preset_name').value = name;
      $('preset_confirm').checked = false;
      setPresetStatus(result.status || 'Пресет сохранён.', false);
      showToast(result.status || 'Пресет сохранён.');
    } catch (error) {
      var message = errorMessage(error, 'Не удалось сохранить пресет.');
      setPresetStatus(message, true);
      showToast(message, 'error');
    } finally {
      button.disabled = false;
      button.textContent = label;
    }
  }

  async function deletePreset() {
    var name = $('preset_select').value || $('preset_name').value.trim();
    if (!name) {
      var warning = '⚠️ Пресет не выбран — удалять нечего.';
      setPresetStatus(warning, true);
      showToast(warning, 'error');
      return;
    }
    var button = $('preset_delete_btn');
    button.disabled = true;
    try {
      var result = await api('/app/api/presets/delete', {
        method: 'POST',
        body: { name: name, confirmed: readChecked('preset_confirm') }
      });
      var choices = updatePresetInventory(result);
      fillPresetSelect(choices, '');
      if ($('preset_name').value.trim() === name) $('preset_name').value = '';
      $('preset_confirm').checked = false;
      setPresetStatus(result.status || 'Пресет удалён.', false);
      showToast(result.status || 'Пресет удалён.');
    } catch (error) {
      var message = errorMessage(error, 'Не удалось удалить пресет.');
      setPresetStatus(message, true);
      showToast(message, 'error');
    } finally {
      button.disabled = false;
    }
  }

  async function applyBuiltin() {
    var name = $('builtin_select').value;
    if (!name) {
      var warning = '⚠️ Выберите готовый профиль.';
      setPresetStatus(warning, true);
      showToast(warning, 'error');
      return;
    }
    var button = $('builtin_apply_btn');
    button.disabled = true;
    try {
      var result = await api('/app/api/builtin/apply', { method: 'POST', body: { name: name } });
      applyValues(result.values || {});
      setPresetStatus(result.status || 'Готовый профиль применён.', false);
      showToast(result.status || 'Готовый профиль применён.');
    } catch (error) {
      var message = errorMessage(error, 'Не удалось применить готовый профиль.');
      setPresetStatus(message, true);
      showToast(message, 'error');
    } finally {
      button.disabled = false;
    }
  }

  /* ---------- URL download and jobs ---------- */

  function updateControls() {
    var active = Boolean(state.activeJob);
    var pending = state.pending;
    var starting = pending.cut || pending.download || pending.reviewRender;
    $('cut_btn').disabled = active || starting;
    $('url_download_btn').disabled = active || starting;
    $('review_render_btn').disabled = active || starting || $('review_panel').classList.contains('hidden');
    var stopDisabled = !active || pending.stop;
    $('stop_btn').disabled = stopDisabled;
    $('player_stop_btn').disabled = stopDisabled;
    Array.prototype.forEach.call(document.querySelectorAll('.shift-btn'), function (button) {
      button.disabled = active || starting || pending.shift;
    });
  }

  async function downloadFromUrl() {
    if (state.activeJob) {
      showToast('Дождитесь завершения текущей задачи.');
      return;
    }
    if (state.pending.download) return;
    var url = $('url_input').value.trim();
    if (!/^https?:\/\//i.test(url)) {
      var warning = '⚠️ Укажите ссылку http(s):// на видео.';
      $('url_status').textContent = warning;
      showToast(warning, 'error');
      return;
    }
    state.pending.download = true;
    updateControls();
    var button = $('url_download_btn');
    var label = button.textContent;
    button.textContent = 'Подготовка…';
    try {
      var result = await api('/app/api/download', {
        method: 'POST',
        body: { url: url, quality: $('url_quality').value || '1080p' }
      });
      $('url_status').textContent = '⏬ Скачивание…';
      startJob(result.job_id, 'download');
    } catch (error) {
      var message = errorMessage(error, 'Не удалось начать загрузку.');
      $('url_status').textContent = message;
      showToast(message, 'error');
    } finally {
      state.pending.download = false;
      button.textContent = label;
      updateControls();
    }
  }

  function updateJobProgress(job, purpose) {
    var percent = Number(job.percent);
    if (!isFinite(percent)) percent = 0;
    percent = Math.max(0, Math.min(100, percent));
    if (job.state === 'done') percent = 100;
    $('job_progress_fill').style.width = percent + '%';
    $('job_progress_pct').textContent = Math.round(percent) + '%';
    if (job.step && typeof job.step === 'object') {
      var title = cleanText([job.step.icon || '', job.step.title || ''].join(' '));
      if (title) $('job_step_title').textContent = title;
    }
    var status = cleanText(job.status || '');
    if (status) $('job_status').textContent = status;
    if (purpose === 'download' && status) $('url_status').textContent = status;
  }

  function startJob(jobId, purpose) {
    state.activeJob = { id: jobId, purpose: purpose };
    $('job_progress_fill').style.width = '0%';
    $('job_progress_pct').textContent = '0%';
    $('job_step_title').textContent = purpose === 'download' ? 'Скачивание…' : purpose === 'review' ? 'Рендер выбранных клипов…' : 'Подготовка…';
    $('job_status').textContent = 'Запуск…';
    if (purpose === 'review') $('review_status').textContent = 'Рендер выбранных клипов…';
    updateControls();
    window.setTimeout(function () { void pollJob(jobId, purpose); }, 250);
  }

  async function pollJob(jobId, purpose) {
    if (!state.activeJob || state.activeJob.id !== jobId) return;
    var job;
    try {
      job = await api('/app/api/job/' + encodeURIComponent(jobId));
    } catch (error) {
      if (!state.activeJob || state.activeJob.id !== jobId) return;
      state.activeJob = null;
      var message = errorMessage(error, 'Не удалось получить состояние задачи.');
      $('job_step_title').textContent = 'Ошибка';
      $('job_status').textContent = message;
      if (purpose === 'download') $('url_status').textContent = message;
      if (purpose === 'review') $('review_status').textContent = message;
      updateControls();
      showToast(message, 'error');
      return;
    }
    if (!state.activeJob || state.activeJob.id !== jobId) return;
    var jobState = String(job.state || 'running');
    updateJobProgress(job, purpose);

    if (jobState === 'running' || jobState === 'queued') {
      if (purpose === 'review') {
        var reviewText = cleanText(job.status || '');
        if (reviewText) $('review_status').textContent = reviewText;
      }
      window.setTimeout(function () { void pollJob(jobId, purpose); }, POLL_DELAY_MS);
      return;
    }

    state.activeJob = null;
    if (jobState === 'review') {
      $('job_step_title').textContent = 'Отбор завершён';
      var reviewStatus = cleanText(job.status || '') || 'Отбор завершён. Отметьте нужные клипы.';
      showReview(job.session || state.lastCutSession, job.review_candidates || [], reviewStatus);
      showToast(reviewStatus);
      updateControls();
      return;
    }
    if (jobState === 'done') {
      $('job_progress_fill').style.width = '100%';
      $('job_progress_pct').textContent = '100%';
      $('job_step_title').textContent = 'Готово';
      var doneStatus = cleanText(job.status || '') || '✅ Готово!';
      if (purpose === 'download') {
        if (job.path && job.url) {
          $('url_status').textContent = doneStatus;
          setSource({ kind: 'local', path: job.path, name: basename(job.path), size: null, url: job.url });
          $('job_status').textContent = doneStatus;
          showToast(doneStatus);
          void loadClips(false);
        } else {
          var noFile = '⚠️ Загрузка завершилась без файла.';
          $('url_status').textContent = noFile;
          $('job_status').textContent = noFile;
          showToast(noFile, 'error');
        }
      } else {
        if (purpose === 'review') hideReview();
        $('job_status').textContent = doneStatus;
        showToast(doneStatus);
        void loadClips(false);
      }
      updateControls();
      return;
    }
    if (jobState === 'stopped') {
      $('job_step_title').textContent = 'Остановлено';
      var stoppedText = cleanText(job.status || '') || '🛑 Обработка остановлена.';
      $('job_status').textContent = stoppedText;
      if (purpose === 'download') $('url_status').textContent = stoppedText;
      if (purpose === 'review') $('review_status').textContent = stoppedText;
      showToast(stoppedText);
      updateControls();
      return;
    }
    // "error" and any unknown terminal state are never shown as a completed job.
    $('job_step_title').textContent = 'Ошибка';
    var errorText = cleanText(job.error || job.status || '') || 'Ошибка обработки.';
    $('job_status').textContent = errorText;
    if (purpose === 'download') $('url_status').textContent = cleanText(job.status || job.error || '') || errorText;
    if (purpose === 'review') $('review_status').textContent = errorText;
    showToast(errorText, 'error');
    updateControls();
  }

  async function stopJob() {
    if (!state.activeJob) {
      showToast('Активной задачи нет.');
      return;
    }
    if (state.pending.stop) return;
    state.pending.stop = true;
    updateControls();
    try {
      var result = await api('/app/api/stop', { method: 'POST', body: {} });
      var text = cleanText(result.status || '') || '🛑 Остановка запрошена.';
      $('job_status').textContent = text;
      showToast(text);
    } catch (error) {
      showToast(errorMessage(error, 'Не удалось остановить обработку.'), 'error');
    } finally {
      state.pending.stop = false;
      updateControls();
    }
  }

  /* ---------- cut and review ---------- */

  async function startCut() {
    if (state.activeJob) {
      showToast('Дождитесь завершения текущей задачи.');
      return;
    }
    if (state.pending.cut) return;
    state.pending.cut = true;
    updateControls();
    var button = $('cut_btn');
    var label = button.textContent;
    button.textContent = 'Подготовка…';
    $('job_step_title').textContent = 'Проверяю источник…';
    try {
      var ok = await resolveSourceForAction();
      if (!ok) {
        var missingPath = !$('local_path').value.trim();
        var noSource = missingPath
          ? '⚠️ Сначала загрузите видео или укажите полный путь к файлу на диске.'
          : '⚠️ Не удалось открыть файл по указанному пути. Проверьте путь и формат видео.';
        $('job_status').textContent = noSource;
        $('job_step_title').textContent = missingPath ? 'Нужен источник' : 'Источник недоступен';
        showToast(noSource, 'error');
        return;
      }
      $('job_step_title').textContent = 'Запуск обработки…';
      var payload = collectPayload();
      var result = await api('/app/api/cut', { method: 'POST', body: payload });
      hideReview();
      state.lastCutSession = result.session || '';
      startJob(result.job_id, 'cut');
    } catch (error) {
      var message = errorMessage(error, 'Не удалось запустить нарезку.');
      $('job_step_title').textContent = 'Ошибка запуска';
      $('job_status').textContent = message;
      showToast(message, 'error');
    } finally {
      state.pending.cut = false;
      button.textContent = label;
      updateControls();
    }
  }

  function hideReview() {
    $('review_panel').classList.add('hidden');
    $('review_list').replaceChildren();
    state.reviewSession = '';
    state.reviewCandidates = [];
    state.reviewSelected = new Set();
    $('review_status').textContent = 'Отметьте нужные клипы и при необходимости сдвиньте границы.';
    $('review_select_all').textContent = 'Выбрать все';
    updateControls();
  }

  function showReview(session, candidates, status) {
    state.reviewSession = session || '';
    state.reviewCandidates = Array.isArray(candidates) ? candidates : [];
    state.reviewSelected = new Set();
    $('review_status').textContent = cleanText(status) || 'Отметьте нужные клипы и при необходимости сдвиньте границы.';
    $('review_panel').classList.remove('hidden');
    renderReviewList();
    updateControls();
  }

  function candidateId(candidate) {
    return String(candidate && candidate.id !== undefined && candidate.id !== null ? candidate.id : '');
  }

  function pruneReviewSelection() {
    var known = new Set(state.reviewCandidates.map(candidateId));
    Array.from(state.reviewSelected).forEach(function (id) {
      if (!known.has(id)) state.reviewSelected.delete(id);
    });
  }

  function updateReviewSelectAllLabel() {
    var allSelected = state.reviewCandidates.length > 0 && state.reviewCandidates.every(function (c) {
      return state.reviewSelected.has(candidateId(c));
    });
    $('review_select_all').textContent = allSelected ? 'Снять выделение' : 'Выбрать все';
  }

  function addBadge(host, text) {
    if (!text) return;
    host.appendChild(make('span', 'badge', text));
  }

  function renderReviewList() {
    var list = $('review_list');
    list.replaceChildren();
    if (!state.reviewCandidates.length) {
      list.appendChild(make('div', 'clip-empty', 'Кандидаты не найдены. Попробуйте изменить настройки отбора или запустить нарезку заново.'));
      updateReviewSelectAllLabel();
      return;
    }
    state.reviewCandidates.forEach(function (candidate, index) {
      var id = candidateId(candidate);
      var selected = state.reviewSelected.has(id);
      var item = make('article', 'review-item' + (selected ? ' is-selected' : ''));
      var checkbox = make('input', 'review-check');
      checkbox.type = 'checkbox';
      checkbox.checked = selected;
      checkbox.dataset.candidateId = id;
      checkbox.setAttribute('aria-label', 'Выбрать кандидата ' + (index + 1));
      item.appendChild(checkbox);

      var main = make('div', 'review-main');
      var titleRow = make('div', 'review-title-row');
      titleRow.appendChild(make('span', 'review-title', (candidate.title && String(candidate.title).trim()) || ('Кандидат ' + (index + 1))));
      var meta = make('div', 'review-meta');
      if (candidate.score !== undefined && candidate.score !== null && candidate.score !== '') addBadge(meta, '★ ' + candidate.score);
      if (isFinite(Number(candidate.duration))) addBadge(meta, formatDuration(candidate.duration));
      if (isFinite(Number(candidate.start)) && isFinite(Number(candidate.end))) {
        addBadge(meta, formatTime(candidate.start) + '–' + formatTime(candidate.end));
      }
      titleRow.appendChild(meta);
      main.appendChild(titleRow);
      main.appendChild(make('div', 'review-text', (candidate.text && String(candidate.text).trim()) || 'Распознанный текст недоступен.'));
      item.appendChild(main);

      var actions = make('div', 'review-item-actions');
      [{ edge: 'start', label: 'Начало' }, { edge: 'end', label: 'Конец' }].forEach(function (group) {
        var wrap = make('div', 'shift-group');
        wrap.appendChild(make('span', 'shift-label', group.label));
        [-1, 1].forEach(function (delta) {
          var button = make('button', 'shift-btn', delta < 0 ? '−1 с' : '+1 с');
          button.type = 'button';
          button.dataset.edge = group.edge;
          button.dataset.delta = String(delta);
          button.disabled = Boolean(state.activeJob) || state.pending.shift || state.pending.reviewRender;
          button.setAttribute('aria-label', group.label + ': ' + (delta < 0 ? 'сдвинуть назад на 1 секунду' : 'сдвинуть вперёд на 1 секунду'));
          button.title = group.label + ': ' + (delta < 0 ? 'на 1 секунду раньше' : 'на 1 секунду позже');
          wrap.appendChild(button);
        });
        actions.appendChild(wrap);
      });
      item.appendChild(actions);
      list.appendChild(item);
    });
    updateReviewSelectAllLabel();
  }

  function toggleSelectAllReview() {
    if (!state.reviewCandidates.length) return;
    var allSelected = state.reviewCandidates.every(function (c) { return state.reviewSelected.has(candidateId(c)); });
    if (allSelected) state.reviewSelected = new Set();
    else state.reviewCandidates.forEach(function (c) { state.reviewSelected.add(candidateId(c)); });
    renderReviewList();
  }

  async function shiftCandidate(candidateIdValue, edge, delta) {
    if (state.activeJob) {
      showToast('Дождитесь завершения рендера.');
      return;
    }
    if (!state.reviewSession) {
      var expired = '⚠️ Нет активной сессии ревью. Запустите отбор заново.';
      $('review_status').textContent = expired;
      showToast(expired, 'error');
      return;
    }
    if (state.pending.shift) return;
    state.pending.shift = true;
    updateControls();
    try {
      var result = await api('/app/api/review/shift', {
        method: 'POST',
        body: { session: state.reviewSession, candidate_id: candidateIdValue, edge: edge, delta: delta }
      });
      if (Array.isArray(result.candidates)) state.reviewCandidates = result.candidates;
      pruneReviewSelection();
      var status = cleanText(result.status || '') || 'Границы обновлены.';
      $('review_status').textContent = status;
      showToast(status);
    } catch (error) {
      if (error && error.data && Array.isArray(error.data.candidates)) {
        state.reviewCandidates = error.data.candidates;
        pruneReviewSelection();
      }
      var message = errorMessage(error, 'Не удалось сдвинуть границу клипа.');
      $('review_status').textContent = message;
      showToast(message, 'error');
    } finally {
      state.pending.shift = false;
      renderReviewList();
      updateControls();
    }
  }

  async function renderReviewSelection() {
    if (state.activeJob) {
      showToast('Дождитесь завершения текущей задачи.');
      return;
    }
    if (state.pending.reviewRender) return;
    if (!state.reviewSession) {
      var noSession = '⚠️ Нет активной сессии ревью. Запустите отбор заново.';
      $('review_status').textContent = noSession;
      showToast(noSession, 'error');
      return;
    }
    var ids = state.reviewCandidates.filter(function (c) { return state.reviewSelected.has(candidateId(c)); }).map(candidateId);
    if (!ids.length) {
      var none = '⚠️ Отметьте хотя бы одного кандидата.';
      $('review_status').textContent = none;
      showToast(none, 'error');
      return;
    }
    state.pending.reviewRender = true;
    updateControls();
    try {
      var payload = Object.assign({}, collectPayload(), { session: state.reviewSession, selected: ids });
      var result = await api('/app/api/review/render', { method: 'POST', body: payload });
      $('review_status').textContent = 'Рендер выбранных клипов…';
      startJob(result.job_id, 'review');
    } catch (error) {
      var message = errorMessage(error, 'Не удалось запустить рендер выбранных клипов.');
      $('review_status').textContent = message;
      showToast(message, 'error');
    } finally {
      state.pending.reviewRender = false;
      updateControls();
    }
  }

  /* ---------- clips ---------- */

  function clipKey(clip) {
    if (!clip) return '';
    return String(clip.relative || clip.url || clip.download_url || clip.name || '');
  }

  function sameClip(a, b) {
    return Boolean(a && b && clipKey(a) && clipKey(a) === clipKey(b));
  }

  function updatePlayerCopy(clip) {
    var text = clip ? String(clip.post_text || clip.copy_text || '') : '';
    if (!text.trim()) {
      clearPlayerCopy();
      return;
    }
    $('player_post').textContent = text;
    $('player_copy').classList.remove('hidden');
  }

  function selectClip(index) {
    var clip = state.clips[index];
    if (!clip) return;
    var video = $('player_video');
    video.pause();
    state.currentClip = clip;
    clearStill();
    $('dropzone').classList.remove('is-dragover');
    state.dragDepth = 0;
    $('drop_overlay').classList.add('hidden');
    video.src = clip.url;
    video.load();
    var title = clip.title || clip.name || 'Готовый клип';
    $('player_label').textContent = title;
    $('player_kind').textContent = 'готовый клип';
    $('player_current').textContent = 'Клип ' + (clip.index !== undefined ? clip.index : index + 1) + ' · ' + title;
    $('player_time').textContent = '00:00 / 00:00';
    $('player_play').textContent = '▶ Воспроизвести';
    updatePlayerCopy(clip);
    syncPhoneRatio();
    Array.prototype.forEach.call($('clips_grid').querySelectorAll('.clip-card'), function (card) {
      card.classList.toggle('is-selected', card.dataset.index === String(index));
    });
  }

  function renderClips(clips) {
    state.clips = Array.isArray(clips) ? clips : [];
    var grid = $('clips_grid');
    grid.replaceChildren();
    var count = state.clips.length;
    $('side_clips').textContent = String(count);
    $('clips_status').textContent = count ? 'Готовых клипов в output: ' + count + '.' : 'Клипов пока нет.';
    if (!count) {
      grid.appendChild(make('div', 'clip-empty', 'Пока нет готовых клипов — нарежьте первый.'));
    }
    state.clips.forEach(function (clip, index) {
      var card = make('article', 'clip-card' + (sameClip(clip, state.currentClip) ? ' is-selected' : ''));
      card.dataset.index = String(index);
      var head = make('div', 'clip-head');
      var titleBlock = make('div', 'clip-title-block');
      titleBlock.tabIndex = 0;
      titleBlock.setAttribute('role', 'button');
      titleBlock.setAttribute('aria-label', 'Открыть клип в плеере');
      titleBlock.title = 'Открыть в плеере';
      titleBlock.appendChild(make('div', 'clip-index', 'Клип ' + (clip.index !== undefined && clip.index !== null ? clip.index : index + 1)));
      titleBlock.appendChild(make('div', 'clip-title', clip.title || clip.name || 'Без названия'));
      head.appendChild(titleBlock);
      var meta = make('div', 'clip-meta');
      if (clip.score !== undefined && clip.score !== null && clip.score !== '') addBadge(meta, '★ ' + clip.score);
      if (isFinite(Number(clip.duration))) addBadge(meta, formatDuration(clip.duration));
      if (clip.format) addBadge(meta, String(clip.format));
      head.appendChild(meta);
      card.appendChild(head);

      var video = make('video', 'clip-video');
      video.controls = true;
      video.preload = 'metadata';
      video.playsInline = true;
      video.setAttribute('playsinline', '');
      video.setAttribute('src', clip.url);
      video.setAttribute('aria-label', 'Просмотр клипа: ' + (clip.title || clip.name || ('Клип ' + (index + 1))));
      video.addEventListener('play', function () {
        if (!sameClip(state.currentClip, clip)) selectClip(index);
      });
      card.appendChild(video);

      var postText = String(clip.post_text || clip.copy_text || '');
      if (postText.trim()) card.appendChild(make('pre', 'clip-post', postText));

      var actions = make('div', 'clip-actions');
      var left = make('div', 'clip-actions-left');
      [{ action: 'copy', label: 'Копировать', cls: 'btn btn-dark btn-xs' },
       { action: 'download', label: 'Скачать', cls: 'btn btn-white btn-xs' },
       { action: 'delete', label: 'Удалить', cls: 'btn btn-danger-ghost btn-xs' }].forEach(function (spec) {
        var button = make('button', spec.cls, spec.label);
        button.type = 'button';
        button.dataset.action = spec.action;
        left.appendChild(button);
      });
      actions.appendChild(left);
      var modeText = clip.mode === 'llm' ? 'LLM-отбор' : clip.mode === 'math' ? 'Математический отбор' : (clip.mode ? String(clip.mode) : '');
      if (modeText) actions.appendChild(make('span', 'clip-mode', modeText));
      card.appendChild(actions);
      grid.appendChild(card);
    });
    if (state.currentClip) {
      var updated = state.clips.find(function (clip) { return sameClip(clip, state.currentClip); });
      if (updated) {
        state.currentClip = updated;
        updatePlayerCopy(updated);
      } else {
        resetPlayerToSource();
      }
    }
  }

  async function copyText(text) {
    var value = String(text || '');
    if (!value) throw new Error('Нет текста для копирования.');
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      try {
        await navigator.clipboard.writeText(value);
        return;
      } catch (_clipboardError) {
        // Fall through to the legacy selection-based path.
      }
    }
    var area = document.createElement('textarea');
    area.value = value;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.top = '0';
    area.style.left = '-9999px';
    area.style.opacity = '0';
    var previousFocus = document.activeElement;
    document.body.appendChild(area);
    try {
      area.focus();
      area.select();
      area.setSelectionRange(0, area.value.length);
      var copied = false;
      try { copied = document.execCommand('copy'); } catch (_commandError) { copied = false; }
      if (!copied) throw new Error('Браузер не разрешил копирование. Выделите текст и скопируйте вручную.');
    } finally {
      if (area.parentNode) area.parentNode.removeChild(area);
      if (previousFocus && typeof previousFocus.focus === 'function') {
        try { previousFocus.focus(); } catch (_focusError) { /* ignore */ }
      }
    }
  }

  function copyClipText(clip) {
    var text = clip ? String(clip.copy_text || clip.post_text || clip.title || '') : '';
    if (!text.trim()) {
      showToast('⚠️ У этого клипа нет описания для копирования.', 'error');
      return;
    }
    copyText(text).then(function () {
      showToast('📋 Текст поста скопирован.');
    }).catch(function (error) {
      showToast(errorMessage(error, 'Не удалось скопировать текст.'), 'error');
    });
  }

  async function deleteClip(clip, button) {
    if (!clip || !clip.relative) {
      showToast('⚠️ Не удалось определить клип для удаления.', 'error');
      return;
    }
    var title = clip.title || clip.name || 'этот клип';
    if (!window.confirm('Удалить клип «' + title + '»? Файл и описание будут удалены без возможности восстановления.')) return;
    if (button) button.disabled = true;
    try {
      var result = await api('/app/api/clips/delete', {
        method: 'POST',
        body: { relative: clip.relative, confirmed: true }
      });
      if (Array.isArray(result.clips)) renderClips(result.clips);
      else await loadClips(false);
      var status = cleanText(result.status || '') || '🗑 Клип удалён.';
      showToast(status);
    } catch (error) {
      if (error && error.data && Array.isArray(error.data.clips)) renderClips(error.data.clips);
      showToast(errorMessage(error, 'Не удалось удалить клип.'), 'error');
    } finally {
      if (button) button.disabled = false;
    }
  }

  async function loadClips(manual) {
    if (state.clipsLoading) return;
    state.clipsLoading = true;
    var button = $('clips_refresh_btn');
    var label = button.textContent;
    button.disabled = true;
    if (manual) button.textContent = 'Обновление…';
    try {
      var result = await api('/app/api/clips');
      renderClips(result.clips || []);
      if (result.disk) $('side_disk').textContent = cleanText(result.disk);
      if (manual) {
        $('clips_status').textContent = state.clips.length
          ? 'Готовых клипов в output: ' + state.clips.length + '. Список обновлён.'
          : 'Клипов пока нет. Список обновлён.';
        showToast('Список клипов обновлён.');
      }
    } catch (error) {
      showToast(errorMessage(error, 'Не удалось обновить список клипов.'), 'error');
    } finally {
      state.clipsLoading = false;
      button.disabled = false;
      button.textContent = label;
    }
  }

  async function openOutputFolder() {
    var button = $('open_folder_btn');
    button.disabled = true;
    try {
      var result = await api('/app/api/folder/open', { method: 'POST', body: {} });
      var status = cleanText(result.status || '');
      showToast(status || 'Папка output открыта.');
    } catch (error) {
      showToast(errorMessage(error, 'Не удалось открыть папку output.'), 'error');
    } finally {
      button.disabled = false;
    }
  }

  /* ---------- events and bootstrap ---------- */

  function bindEvents() {
    var video = $('player_video');
    video.muted = true;
    syncMuteLabel();
    ['loadedmetadata', 'durationchange', 'timeupdate', 'seeked', 'emptied'].forEach(function (eventName) {
      video.addEventListener(eventName, updatePlayerTime);
    });
    video.addEventListener('play', syncPlayLabel);
    video.addEventListener('pause', syncPlayLabel);
    video.addEventListener('ended', syncPlayLabel);
    video.addEventListener('error', function () {
      if (!video.getAttribute('src')) return;
      showToast('⚠️ Не удалось воспроизвести видео в браузере. Проверьте формат или выберите другой файл.', 'error');
    });
    $('player_play').addEventListener('click', function () { void togglePlayback(); });
    $('player_video').addEventListener('click', function () { void togglePlayback(); });
    $('player_mute').addEventListener('click', function () {
      video.muted = !video.muted;
      syncMuteLabel();
    });

    var dropzone = $('dropzone');
    dropzone.addEventListener('click', function (event) {
      if (event.target.closest('button,input,video,.still-layer')) return;
      if ($('drop_overlay').classList.contains('hidden')) void togglePlayback();
      else $('upload_input').click();
    });
    dropzone.addEventListener('keydown', function (event) {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      if (event.target.closest('button,input')) return;
      event.preventDefault();
      if ($('drop_overlay').classList.contains('hidden')) void togglePlayback();
      else $('upload_input').click();
    });
    $('upload_button').addEventListener('click', function (event) {
      event.stopPropagation();
      if (!state.pending.upload) $('upload_input').click();
    });
    $('upload_input').addEventListener('change', function () {
      var file = $('upload_input').files && $('upload_input').files[0];
      if (file) void uploadFile(file);
    });
    dropzone.addEventListener('dragenter', function (event) {
      event.preventDefault();
      state.dragDepth += 1;
      dropzone.classList.add('is-dragover');
    });
    dropzone.addEventListener('dragover', function (event) {
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
      dropzone.classList.add('is-dragover');
    });
    dropzone.addEventListener('dragleave', function (event) {
      event.preventDefault();
      state.dragDepth = Math.max(0, state.dragDepth - 1);
      if (state.dragDepth === 0) dropzone.classList.remove('is-dragover');
    });
    dropzone.addEventListener('drop', function (event) {
      event.preventDefault();
      state.dragDepth = 0;
      dropzone.classList.remove('is-dragover');
      var files = event.dataTransfer && event.dataTransfer.files;
      if (!files || !files.length) return;
      if (files.length > 1) showToast('Будет использован первый перетащенный файл.');
      void uploadFile(files[0]);
    });
    $('still_close').addEventListener('click', clearStill);

    $('local_path_btn').addEventListener('click', async function () {
      var button = $('local_path_btn');
      var label = button.textContent;
      button.disabled = true;
      try {
        var ok = await loadLocalSource({ notify: true });
        if (ok) {
          $('job_step_title').textContent = 'Видео выбрано';
          $('job_status').textContent = 'Проверьте настройки и нажмите «Нарезать клипы» или «Проверить кадр».';
        }
      } finally {
        button.disabled = false;
        button.textContent = label;
      }
    });
    $('local_path').addEventListener('keydown', function (event) {
      if (event.key === 'Enter') {
        event.preventDefault();
        $('local_path_btn').click();
      }
    });
    $('url_download_btn').addEventListener('click', function () { void downloadFromUrl(); });
    $('check_frame_btn').addEventListener('click', function () { void checkFrame(); });
    $('cut_btn').addEventListener('click', function () { void startCut(); });
    $('stop_btn').addEventListener('click', function () { void stopJob(); });
    $('player_stop_btn').addEventListener('click', function () { void stopJob(); });

    $('format_cards').addEventListener('click', function (event) {
      var button = event.target.closest('[data-format]');
      if (!button) return;
      $('clip_format').value = button.dataset.format;
      syncFormatCards();
    });
    $('profile_cards').addEventListener('click', function (event) {
      var button = event.target.closest('[data-profile]');
      if (!button) return;
      $('content_profile').value = button.dataset.profile;
      syncModeCards();
    });
    RANGE_FIELDS.forEach(function (id) {
      $(id).addEventListener('input', syncLabels);
      $(id).addEventListener('change', syncLabels);
    });

    $('preset_select').addEventListener('change', function () {
      if ($('preset_select').value) $('preset_name').value = $('preset_select').value;
    });
    $('preset_apply_btn').addEventListener('click', function () { void applyPreset(); });
    $('preset_save_btn').addEventListener('click', function () { void savePreset(); });
    $('preset_delete_btn').addEventListener('click', function () { void deletePreset(); });
    $('builtin_apply_btn').addEventListener('click', function () { void applyBuiltin(); });

    $('llm_provider_btn').addEventListener('click', function () { void loadProvider(true); });
    $('llm_provider').addEventListener('change', function () { void loadProvider(false); });
    $('tg_test_btn').addEventListener('click', async function () {
      var button = $('tg_test_btn');
      var label = button.textContent;
      button.disabled = true;
      button.textContent = 'Проверяю…';
      $('tg_status').textContent = 'Отправляю тестовое сообщение…';
      try {
        var result = await api('/app/api/telegram/test', {
          method: 'POST',
          body: { tg_bot_token: $('tg_bot_token').value, tg_chat_id: $('tg_chat_id').value.trim() }
        });
        var status = cleanText(result.status || '') || 'Проверка Telegram завершена.';
        $('tg_status').textContent = status;
        showToast(status, result.ok === false || isWarning(status) ? 'error' : undefined);
      } catch (error) {
        var message = errorMessage(error, 'Не удалось проверить Telegram.');
        $('tg_status').textContent = message;
        showToast(message, 'error');
      } finally {
        button.disabled = false;
        button.textContent = label;
      }
    });

    $('review_select_all').addEventListener('click', toggleSelectAllReview);
    $('review_render_btn').addEventListener('click', function () { void renderReviewSelection(); });
    $('review_list').addEventListener('change', function (event) {
      var checkbox = event.target.closest('.review-check');
      if (!checkbox) return;
      var id = checkbox.dataset.candidateId;
      if (!id) return;
      if (checkbox.checked) state.reviewSelected.add(id);
      else state.reviewSelected.delete(id);
      var item = checkbox.closest('.review-item');
      if (item) item.classList.toggle('is-selected', checkbox.checked);
      updateReviewSelectAllLabel();
    });
    $('review_list').addEventListener('click', function (event) {
      var button = event.target.closest('.shift-btn');
      if (!button || button.disabled) return;
      var item = button.closest('.review-item');
      var checkbox = item && item.querySelector('.review-check');
      var id = checkbox && checkbox.dataset.candidateId;
      var edge = button.dataset.edge;
      var delta = Number(button.dataset.delta);
      if (!id || (edge !== 'start' && edge !== 'end') || !isFinite(delta)) return;
      event.preventDefault();
      void shiftCandidate(id, edge, delta);
    });

    $('clips_refresh_btn').addEventListener('click', function () { void loadClips(true); });
    $('open_folder_btn').addEventListener('click', function () { void openOutputFolder(); });
    $('clips_grid').addEventListener('click', function (event) {
      var card = event.target.closest('.clip-card');
      if (!card) return;
      var clip = state.clips[Number(card.dataset.index)];
      if (!clip) return;
      var actionButton = event.target.closest('button[data-action]');
      if (actionButton) {
        var action = actionButton.dataset.action;
        if (action === 'copy') copyClipText(clip);
        else if (action === 'download') {
          var link = document.createElement('a');
          link.href = clip.download_url || clip.url;
          link.download = clip.name || '';
          link.style.display = 'none';
          document.body.appendChild(link);
          link.click();
          link.remove();
          showToast('⬇ Скачивание клипа началось.');
        } else if (action === 'delete') {
          void deleteClip(clip, actionButton);
        }
        return;
      }
      if (event.target.closest('video')) return;
      selectClip(Number(card.dataset.index));
    });
    $('clips_grid').addEventListener('keydown', function (event) {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      var titleBlock = event.target.closest('.clip-title-block');
      if (!titleBlock) return;
      event.preventDefault();
      var card = titleBlock.closest('.clip-card');
      if (card) selectClip(Number(card.dataset.index));
    });
    $('player_copy_btn').addEventListener('click', function () {
      if (state.currentClip) copyClipText(state.currentClip);
      else {
        var text = $('player_post').textContent;
        if (!text) { showToast('⚠️ Нет текста для копирования.', 'error'); return; }
        copyText(text).then(function () { showToast('📋 Текст поста скопирован.'); })
          .catch(function (error) { showToast(errorMessage(error, 'Не удалось скопировать текст.'), 'error'); });
      }
    });
  }

  async function init() {
    bindEvents();
    try {
      var data = await api('/app/api/bootstrap');
      state.bootstrap = data || {};
      state.presets = state.bootstrap.presets && typeof state.bootstrap.presets === 'object' ? state.bootstrap.presets : {};
      state.profiles = Array.isArray(state.bootstrap.profiles) ? state.bootstrap.profiles : [];
      fillSelect('whisper_language', state.bootstrap.whisper_languages || []);
      fillSelect('layout_mode', state.bootstrap.layout_modes || []);
      fillSelect('crop_offset', state.bootstrap.crop_offsets || []);
      fillSelect('webcam_pos', state.bootstrap.webcam_positions || []);
      fillSelect('subtitle_style', state.bootstrap.subtitle_styles || []);
      fillSelect('retention_style', state.bootstrap.retention_styles || []);
      fillSelect('llm_provider', state.bootstrap.llm_providers || []);
      fillSelect('builtin_select', Object.keys(state.bootstrap.builtin_layouts || {}), '— выберите профиль —');
      fillPresetSelect(state.bootstrap.preset_choices || Object.keys(state.presets), '');
      renderProfileCards();
      applyValues(state.bootstrap.defaults || {});

      var flags = state.bootstrap.defaults || {};
      $('llm_key_input').value = '';
      $('tg_bot_token').value = '';
      $('llm_key_input').placeholder = flags.llm_key_configured
        ? 'Ключ уже сохранён в окружении — оставьте поле пустым'
        : 'API Key провайдера (можно в .env)';
      $('tg_bot_token').placeholder = flags.tg_token_configured
        ? 'Токен сохранён в окружении — оставьте поле пустым'
        : 'Токен Telegram-бота';
      $('tg_chat_id').placeholder = flags.tg_chat_configured
        ? 'Chat ID сохранён в окружении — оставьте пустым'
        : 'Telegram Chat ID';
      $('side_disk').textContent = cleanText(state.bootstrap.disk || '—') || '—';
      if (state.bootstrap.face_detection === false) {
        $('side_note').textContent = String($('side_note').textContent || '') + ' · Автоцентр вебки по лицу недоступен: не найдена модель YuNet.';
      }
      renderClips(state.bootstrap.clips || []);
      syncLabels();
      syncModeCards();
      updateControls();
    } catch (error) {
      var message = errorMessage(error, 'Не удалось загрузить настройки интерфейса.');
      showToast(message, 'error');
      $('job_step_title').textContent = 'Ошибка загрузки';
      $('job_status').textContent = message;
      $('side_note').textContent = 'Сервер не ответил на запрос настроек. Обновите страницу после запуска приложения.';
      updateControls();
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', function () { void init(); });
  else void init();
})();
