# NeuroSafe Studio على Windows 11 وWSL

واجهة بحثية للمحاكاة والتحكم الآمن في Gazebo. يعمل عرض الواجهة على Windows، بينما يبقى ROS 2 وGazebo داخل WSL؛ لا يحتوي ملف EXE على ROS أو Gazebo.

## المتطلبات

- Windows 11، وPython ‏3.12 أو 3.11 مع إمكانية إنشاء `venv` واستخدام `pip` على Windows.
- WSL وتوزيعة `Ubuntu-24.04`، وROS 2 Jazzy في `/opt/ros/jazzy`، وGazebo Harmonic (`gz-sim 8.x`)، و`colcon`.
- وحدة `venv` و`ensurepip` لـPython 3.12 داخل Ubuntu. لا يحتاج المثبت إلى `pip` المثبت على مستوى نظام WSL.
- تعريف `studio` و`dashboard` ضمن extras في `pyproject.toml`، وحزمة `neurosafe_studio` التي تتضمن `__main__.py`. يفترض التشغيل أن الواجهة تقبل `--repo PATH --distro NAME`، وأن entry point باسم `neurosafe-studio` متاح كذلك.
- اتصال بالإنترنت أو حزم مخزنة مسبقًا **عند التثبيت الأول فقط**. بعد اكتمال التثبيت لا يحتاج التشغيل المعتاد إلى الإنترنت.

## التثبيت والتشغيل

من PowerShell غير مرفوع الصلاحيات، ومن جذر المستودع:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\install_neurosafe_studio.ps1 -RunTests
```

ينشئ المثبت `.venv-studio` ويثبت المشروع بصيغة قابلة للتعديل مع `[studio,dashboard]`، ويهيئ `.venv-wsl` باستخدام `--system-site-packages`. يتخطى `pip` و`colcon` عندما تكون البيئة والبناء الحاليان جاهزين. لا يستخدم `sudo`، ولا يرقّي حزم ROS أو Gazebo.

للتشغيل الافتراضي باستخدام `pythonw -m neurosafe_studio`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch_neurosafe_studio.ps1
```

يمرر المشغّل مسار المستودع واسم التوزيعة، ويضبط أيضًا `NEUROSAFE_REPO_ROOT` و`NEUROSAFE_WSL_DISTRO` للعملية. تُحفظ الإعدادات محليًا في `.neurosafe-studio/settings.json`. تُنشأ اختصارات Desktop وStart Menu للمستخدم الحالي ما لم يُستخدم `-NoShortcuts`.

### خيارات المثبت

| الخيار | الأثر |
|---|---|
| `-SkipWsl` | يتخطى فحوصات WSL وتهيئتها وبناء ROS؛ مناسب لفحص جزء Windows فقط. |
| `-ForceBuild` | يفرض `colcon build` لحزمة `neurosafe_ros` حتى لو بدا البناء حديثًا. |
| `-NoShortcuts` | لا ينشئ اختصارات Desktop أو Start Menu. |
| `-RunTests` | يضيف extras الخاصة بـ`dev` و`eeg` ويشغّل pytest سريعًا مع استبعاد الاختبارات المعلّمة `slow`. |
| `-BuildExe` | يبني `packaging/dist/NeuroSafe Studio.exe` اختياريًا ويستخدمه للاختصارات. |
| `-Distro NAME` | يحدد اسم توزيعة WSL؛ الافتراضي `Ubuntu-24.04`. |
| `-Uninstall` | يزيل الاختصارات والبيئتين وملف EXE الناتج فقط، مع الإبقاء على الإعدادات والبيانات والنتائج. |

مثال لتثبيت Windows دون لمس WSL أو إنشاء اختصارات:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\install_neurosafe_studio.ps1 -SkipWsl -NoShortcuts
```

## ملف EXE الاختياري

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\packaging\build_neurosafe_studio.ps1 -InstallBuildDependencies
```

يستخدم البناء `.venv-studio` افتراضيًا، ويستعمل `packaging/assets/neurosafe_studio.ico` كأيقونة إن وجد، ثم يحاول ملف PNG بالاسم نفسه. ملف spec يستبعد وحدات ROS/Gazebo صراحةً ولا يضيف `ros2_ws` أو النتائج البحثية. يظل WSL مطلوبًا للمحاكاة، ولا حاجة إلى EXE عند استخدام مشغّل `pythonw`.

## أزرار الواجهة وسلوكها

- **تشغيل الكل:** يبدأ Gazebo وعقد ROS وجسر القياسات ضمن مجموعة عمليات مملوكة للتطبيق. يمكن تشغيل Gazebo أو ROS منفصلين أيضًا.
- **Robot / Wheelchair وBasic / Terrain:** يختار أحد ملفات المنصة والعالمين الموجودين في المستودع فقط. لا يوجد خيار لجهاز حقيقي.
- **Integrated / EEG replay:** يشغّل القنوات المحاكاة المتكاملة أو ملف تنبؤات EEG حقيقيًا موجودًا داخل WSL. يكرر نمط Integrated السيناريو الحتمي كي تبقى الإشارات متاحة أثناء بدء WSL/Gazebo البطيء وأثناء الاستخدام التفاعلي، بينما تكون إعادة EEG المسجل تمريرة واحدة. يُرفض مسار CSV الفارغ أو غير الموجود بدل اختلاق بيانات.
- **إيقاف عمليات التطبيق:** ينهي فقط مجموعات العمليات التي بدأها التطبيق؛ لا يوقف توزيعة WSL أو عمليات المستخدم الأخرى.
- **إيقاف طارئ:** ينشر طلب `Bool(data=True)` على `/neurosafe/emergency_stop` بجودة خدمة reliable وtransient-local. رسالة `requested` تؤكد إرسال الطلب فقط، لا وصوله أو تنفيذ حركة عتادية.
- **Pause / Resume:** يطلبان إيقاف فيزياء عالم Gazebo أو استئنافها. كلاهما لا يحرر الإيقاف الطارئ؛ يلزم **Release emergency stop** صريحًا قبل استعادة الحركة.
- **Reset:** يعيد ضبط العالم ويمسح القياسات المشتقة منه بعد نجاح الخدمة، ولا يعيد تشغيل عقد ROS أو يعيد برمجة مصادر EEG/intent.
- **Open Live Demonstration:** يشغّل تطبيق Streamlit الحالي على loopback ويفتح صفحته المحلية.
- **Experiments:** يشغّل `neurosafe integrated-sim` الحقيقي تسلسليًا للبذور المحددة، والافتراضي `1..10`، ويصدر JSON وCSV مع رموز الخروج والمخرجات والـcommit.

تُعرض أعمار القياسات وحداثتها وأسماء عقد ROS من الرسم الفعلي. الاتصال بمقبس companion وحده لا يعني جاهزية المحاكاة. القيم المفقودة تظهر `unavailable`. عند فشل بدء سيناريو راجع تبويب السجلات وفحوصات WSL أدناه بدل تكرار الضغط على زر التشغيل.

## حدود الأمان

NeuroSafe Studio أداة بحث ومحاكاة وليست جهازًا طبيًا أو وحدة أمان معتمدة. لا تستخدم مخرجات EEG أو النموذج للتحكم في كرسي متحرك أو روبوت حقيقي دون مراجعة مستقلة، ومحددات حركة، وإيقاف طوارئ عتادي، وسلسلة أمان ملائمة للمخاطر. نجاح المحاكاة لا يثبت الأمان السريري أو سلامة الروبوت الحقيقي.

## استكشاف الأخطاء

- **لا يوجد extra باسم `studio`:** أكمل تعريف الحزمة في `pyproject.toml` أولًا؛ لا يغيّر هذا المثبت ملف المشروع.
- **Python غير موجود:** ثبّت Python ‏3.12 أو 3.11 للمستخدم الحالي، ثم تأكد من `py -3.12 -V` أو `py -3.11 -V`.
- **التوزيعة غير موجودة:** نفّذ `wsl -l -v` ومرر الاسم الظاهر عبر `-Distro`.
- **`venv/ensurepip` غير متاح في WSL:** اطلب من مسؤول الجهاز توفير حزمة Ubuntu المناسبة `python3.12-venv`. المثبت لن يستخدم `sudo` ولن يثبت حزم نظام بنفسه.
- **فشل فحص ROS/Gazebo:** تحقق داخل Ubuntu من `source /opt/ros/jazzy/setup.bash` و`ros2 --help` و`gz sim --versions` و`colcon --help`. الإصدار المطلوب من Gazebo Sim هو ‏8.x.
- **بناء ROS قديم أو متضرر:** أعد التثبيت مع `-ForceBuild`. لا تُحذف نتائج البحث بهذا الخيار.
- **أخطاء الواجهة غير ظاهرة مع `pythonw`:** شغّل النسخة ذات الطرفية للتشخيص:

  ```powershell
  .\.venv-studio\Scripts\python.exe -m neurosafe_studio --repo "$PWD" --distro Ubuntu-24.04
  ```

- **فشل بناء EXE:** تأكد من تثبيت PyInstaller في `.venv-studio` أو استخدم `-InstallBuildDependencies`، ثم راجع سجل البناء في `packaging/build`.

## الإزالة

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\install_neurosafe_studio.ps1 -Uninstall
```

لا يحذف الأمر `.neurosafe-studio` أو `data` أو `reports` أو `artifacts` أو `config` أو نتائج بحث المستخدم، ولا يحذف مجلدات بناء ROS. يزيل فقط الاختصارات، و`.venv-studio`، و`.venv-wsl` ما لم يُستخدم `-SkipWsl`، وملف EXE المعروف في `packaging/dist`.

هذه الملفات توفر آلية التثبيت فقط؛ لا تعني صياغتها أن التثبيت أو اختبارات الواجهة أو بناء EXE قد نُفذت على الجهاز.
