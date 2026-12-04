# s_tools

**Русский** · [English](#english)

Ноды ComfyUI для загрузки, сохранения и текстурирования 3D-моделей, работы с UV-развёрткой и предпросмотра. Устанавливаются автоматически установщиком из репозиториев:

- [sofiakholina-3D-Generation](https://github.com/sofiakholina/sofiakholina-3D-Generation) — генерация 3D-модели (без текстуры) по одному или нескольким видам в ComfyUI;
- [sofiakholina-3D-Texturing](https://github.com/sofiakholina/sofiakholina-3D-Texturing) — текстурирование своей 3D-модели по 1–4 референсам в ComfyUI.

## Ноды

| Нода | Что делает |
|---|---|
| **Save 3D** | Сохраняет модель в FBX / OBJ / GLB, с текстурой (PNG рядом с FBX/OBJ, внутри GLB). Сохраняет реальный размер модели. При подключении исходной топологии сохраняет полигоны OBJ/FBX при экспорте в OBJ/FBX. Кнопки Save (сохранить последний результат без повторного запуска) и Choose folder. |
| **Mesh Clay** | Серый материал «clay» для просмотра 3D без цветов и текстур. |
| **Load Image (optional)** | Загрузка изображения, которую можно оставить пустой. Кнопка Clear очищает выбранное изображение. |
| **Path to a 3D model** | Загрузка OBJ, FBX, GLB, PLY, STL по пути к файлу или перетаскиванием. New UV — новая UV-развёртка, Keep your UV — сохранить свою. Передаёт исходную топологию OBJ/FBX в Save 3D. |
| **UltraTex Bake 6/10** | Запекание текстуры по 6 или 10 видам. |
| **Save Parts** | Сохраняет части уже сегментированной модели отдельными OBJ рядом с исходной моделью. |
| **UltraTex — matched native conditioning** / **UltraTex — native Euler / UNO / atlas noise** | Служебные ноды подготовки данных и нативной генерации видов для UltraTex. |
| **UltraTex — aligned native conditions** / **UltraTex — views for SUltraTexBake** | Служебные ноды подготовки условий генерации и видов для запекания. |

Прежние ноды UltraTex Mesh, UltraTex View Gray (Klein input), UltraTex Side From Front/Back, UltraTex Photo Views (-> 6 slots), UltraTex Mesh (GGUF), UltraTex View Count (GGUF) и UltraTex Cache -> temp сохранены для совместимости со старыми workflow.

### Единицы в Save 3D

FBX и GLB хранят реальный размер сами. У OBJ единиц нет, поэтому OBJ записывается в единицах сцены: скрытая настройка `save_units` (по умолчанию mm) должна совпадать с единицами сцены 3ds Max (Customize → Units Setup → System Unit Setup). В Nodes 2.0 скрытые настройки открываются кнопкой «Показать расширенные входные данные».

## Ручная установка

1. Закройте ComfyUI. Скачайте [main.zip](https://github.com/sofiakholina/sofiakholina-s_tools/archive/refs/heads/main.zip) (или зелёная кнопка **Code** вверху страницы → **Download ZIP**).
2. Распакуйте архив, переименуйте папку `sofiakholina-s_tools-main` в `s_tools` и положите её в папку `custom_nodes`:
   - Comfy Desktop: `C:\Users\<имя пользователя>\AppData\Local\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\custom_nodes` (если установка названа иначе, замените первое `ComfyUI` после `ComfyUI-Installs` на её имя).
   - Portable: `<папка, куда вы распаковали Portable>\ComfyUI_windows_portable\ComfyUI\custom_nodes`.

   **Важно (!): внутри папки s_tools сразу должен быть набор файлов, а не ещё одна папка. Если s_tools уже установлен, не создавайте вторую копию.**
3. Запустите ComfyUI.

Для основных нод Generation достаточно стандартного окружения ComfyUI. Для актуального Texturing требуется ComfyUI 0.47.1 или новее, [ComfyUI-UltraTex](https://github.com/visualbruno/ComfyUI-UltraTex) и библиотеки `trimesh`, `moderngl`, `xatlas`, `scipy`. Используйте [инструкцию Texturing](https://github.com/sofiakholina/sofiakholina-3D-Texturing/blob/main/MANUAL_INSTALL.md) или автоматический установщик. Для Save Parts при обработке нераспределённых полигонов используется `scipy`. Прежние GGUF-ноды могут требовать [UltraTex-ComfyUI-nodes](https://github.com/Mstafa-awad/UltraTex-ComfyUI-nodes); актуальный Texturing их не устанавливает.

## Лицензия

GPL-3.0 (см. [LICENSE](LICENSE)). Ноды s_tools для GGUF-варианта работают вместе с нодами MostAadTech (GPL-3.0).

---

<a name="english"></a>
## English

ComfyUI nodes for loading, saving and texturing 3D models, working with UVs and previewing meshes. Installed automatically by the installers in:

- [sofiakholina-3D-Generation](https://github.com/sofiakholina/sofiakholina-3D-Generation) — generate an untextured 3D model from one or more views in ComfyUI;
- [sofiakholina-3D-Texturing](https://github.com/sofiakholina/sofiakholina-3D-Texturing) — texture your own 3D model from 1–4 reference images in ComfyUI.

### Nodes

| Node | What it does |
|---|---|
| **Save 3D** | Saves a model as FBX / OBJ / GLB with its texture (PNG next to FBX/OBJ, embedded in GLB). Preserves real-world size. When the original topology is connected, preserves OBJ/FBX polygons when exporting to OBJ/FBX. Save button (saves the last result without re-running) and Choose folder. |
| **Mesh Clay** | Grey "clay" material for previewing 3D without colours or textures. |
| **Load Image (optional)** | Image upload that may stay empty. Clear removes the selected image. |
| **Path to a 3D model** | Loads OBJ, FBX, GLB, PLY or STL from a file path or by drag-and-drop. New UV creates a new UV layout; Keep your UV keeps your existing layout. Passes original OBJ/FBX topology to Save 3D. |
| **UltraTex Bake 6/10** | Bakes textures from 6 or 10 views. |
| **Save Parts** | Saves parts of an already segmented mesh as separate OBJ files next to the source model. |
| **UltraTex — matched native conditioning** / **UltraTex — native Euler / UNO / atlas noise** | Helper nodes for preparing inputs and native view generation for UltraTex. |
| **UltraTex — aligned native conditions** / **UltraTex — views for SUltraTexBake** | Helper nodes for preparing generation conditions and views for baking. |

The previous UltraTex Mesh, UltraTex View Gray (Klein input), UltraTex Side From Front/Back, UltraTex Photo Views (-> 6 slots), UltraTex Mesh (GGUF), UltraTex View Count (GGUF) and UltraTex Cache -> temp nodes are retained for compatibility with older workflows.

#### Units in Save 3D

FBX and GLB store the real size themselves. OBJ has no units, so OBJ is written in your scene units: the advanced setting `save_units` (default mm) must match your 3ds Max scene units (Customize → Units Setup → System Unit Setup). In Nodes 2.0, advanced settings are shown with the "Show advanced inputs" button.

### Manual install

1. Close ComfyUI. Download [main.zip](https://github.com/sofiakholina/sofiakholina-s_tools/archive/refs/heads/main.zip) (or click the green **Code** button at the top of the page → **Download ZIP**).
2. Unpack it, rename the `sofiakholina-s_tools-main` folder to `s_tools` and put it into the `custom_nodes` folder:
   - Comfy Desktop: `C:\Users\<user name>\AppData\Local\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\custom_nodes` (if your installation has a different name, replace the first `ComfyUI` after `ComfyUI-Installs` with that name).
   - Portable: `<folder where you unpacked Portable>\ComfyUI_windows_portable\ComfyUI\custom_nodes`.

   **Important: the files must be directly inside the s_tools folder, not in another nested folder. If s_tools is already installed, do not create a second copy.**
3. Start ComfyUI.

The main Generation nodes use the standard ComfyUI environment. Current Texturing requires ComfyUI 0.47.1 or later, [ComfyUI-UltraTex](https://github.com/visualbruno/ComfyUI-UltraTex) and the `trimesh`, `moderngl`, `xatlas`, `scipy` libraries. Follow the [Texturing manual installation instructions](https://github.com/sofiakholina/sofiakholina-3D-Texturing/blob/main/MANUAL_INSTALL.md#english) or use its automatic installer. Save Parts uses `scipy` when processing unassigned faces. The previous GGUF nodes may require [UltraTex-ComfyUI-nodes](https://github.com/Mstafa-awad/UltraTex-ComfyUI-nodes); current Texturing does not install it.

### License

GPL-3.0 (see [LICENSE](LICENSE)). The GGUF helper nodes work together with MostAadTech's nodes (GPL-3.0).
