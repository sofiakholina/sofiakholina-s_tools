# s_tools

**Русский** · [English](#english)

Ноды ComfyUI для загрузки, сохранения, предпросмотра, работы с UV и текстурирования 3D-моделей. Созданы для workflow из репозиториев [3D-Generation](https://github.com/sofiakholina/sofiakholina-3D-Generation) и [3D-Texturing](https://github.com/sofiakholina/sofiakholina-3D-Texturing).

## Ноды

| Нода | Функция |
|---|---|
| **Save 3D** | Сохраняет FBX / OBJ / GLB в реальном размере. Текстуры PNG сохраняются рядом с FBX/OBJ или внутри GLB. При подключении исходной топологии сохраняет полигоны при экспорте из OBJ/FBX в OBJ/FBX. **Save** сохраняет последний результат без повторного запуска, **Choose folder** выбирает папку. |
| **Mesh Clay** | Серый материал «clay» для просмотра 3D без цветов и текстур. |
| **Load Image (optional)** | Загрузка изображения, которую можно оставить пустой. Кнопка Clear очищает выбранное изображение. |
| **Path to a 3D model** | Загружает OBJ, FBX, GLB, PLY или STL по пути или перетаскиванием. **New UV** создаёт развёртку, **Keep your UV** сохраняет существующую. Передаёт исходную топологию OBJ/FBX в Save 3D. |
| **UltraTex Bake 6/10** | Запекание текстуры по 6 или 10 видам. |
| **Save Parts** | Сохраняет части уже сегментированной модели отдельными OBJ рядом с исходной моделью. При обработке нераспределённых полигонов использует `scipy`. |
| **Служебные ноды UltraTex** | Готовят данные и виды для генерации и запекания. |

Ноды GGUF работают с [UltraTex-ComfyUI-nodes от MostAadTech](https://github.com/Mstafa-awad/UltraTex-ComfyUI-nodes) (GPL-3.0).

**Единицы в Save 3D.** FBX и GLB хранят масштаб. Для OBJ выберите в `save_units` единицы сцены вашей 3D-программы. По умолчанию — mm. В Nodes 2.0 настройка доступна через «Показать расширенные входные данные».

## Ручная установка

1. Закройте ComfyUI и скачайте [main.zip](https://github.com/sofiakholina/sofiakholina-s_tools/archive/refs/heads/main.zip).
2. Распакуйте архив, переименуйте `sofiakholina-s_tools-main` в `s_tools` и поместите папку в `custom_nodes` вашей установки ComfyUI. Важно: внутри папки сразу должен быть набор файлов, а не ещё одна папка.
3. Запустите ComfyUI.

При обновлении замените существующую папку `s_tools`.

## Лицензия

GPL-3.0 (см. [LICENSE](LICENSE)).

---

<a name="english"></a>
## English

ComfyUI nodes for loading, saving, previewing, working with UVs, and texturing 3D models. Created for workflows in the [3D-Generation](https://github.com/sofiakholina/sofiakholina-3D-Generation) and [3D-Texturing](https://github.com/sofiakholina/sofiakholina-3D-Texturing) repositories.

### Nodes

| Node | Function |
|---|---|
| **Save 3D** | Saves FBX / OBJ / GLB at real-world scale. PNG textures are saved alongside FBX/OBJ or inside GLB. When the original topology is connected, polygons are preserved when exporting from OBJ/FBX to OBJ/FBX. **Save** saves the latest result without rerunning; **Choose folder** selects a folder. |
| **Mesh Clay** | Grey “clay” material for viewing 3D models without colours or textures. |
| **Load Image (optional)** | An image input that can be left empty. The Clear button clears the selected image. |
| **Path to a 3D model** | Loads OBJ, FBX, GLB, PLY, or STL by file path or drag-and-drop. **New UV** creates a UV unwrap; **Keep your UV** preserves the existing UVs. Passes the original OBJ/FBX topology to Save 3D. |
| **UltraTex Bake 6/10** | Bakes textures from 6 or 10 views. |
| **Save Parts** | Saves parts of an already segmented model as separate OBJ files next to the source model. Uses `scipy` when processing unassigned polygons. |
| **UltraTex helper nodes** | Prepare data and views for generation and baking. |

The GGUF nodes work with [UltraTex-ComfyUI-nodes by MostAadTech](https://github.com/Mstafa-awad/UltraTex-ComfyUI-nodes) (GPL-3.0).

**Units in Save 3D.** FBX and GLB store scale. For OBJ, set `save_units` to match the scene units in your 3D application. The default is mm. In Nodes 2.0, the setting is available through “Show advanced inputs”.

### Manual install

1. Close ComfyUI and download [main.zip](https://github.com/sofiakholina/sofiakholina-s_tools/archive/refs/heads/main.zip).
2. Extract the archive, rename `sofiakholina-s_tools-main` to `s_tools`, and place the folder in `custom_nodes` in your ComfyUI installation. Important: the files must be directly inside the folder, not inside another nested folder.
3. Start ComfyUI.

When updating, replace the existing `s_tools` folder.

### License

GPL-3.0 (see [LICENSE](LICENSE)).
